# Preprint-Matched Summary (`arXiv:2608.08489`)

This folder consolidates all **experimentally validated 5-fold CV + held-out test results** in the exact table and figure format of `arXiv:2608.08489` (*No Unique Minimizer, No Problem: On the Consistency of Robust Neural Classifiers*). All raw folds and diagnostic plots remain archived in `../NoisyData-5CV/` and `../CleanData-5CV/`.

* **Overleaf-ready LaTeX tables (`booktabs`):** [`tables/`](tables/)
* **Publication figures (vector `.pdf` + 300 DPI `.png`):** [`figures/`](figures/)
* **Ready-to-paste Section 4 LaTeX draft:** [`EXPERIMENTS_SECTION_DRAFT.tex`](EXPERIMENTS_SECTION_DRAFT.tex)

**Protocol:** 5-fold stratified CV on the official development pool $\rightarrow$ SDIV $(\beta^*, \lambda^*)$ selected strictly on validation (zero test leakage) $\rightarrow$ single final refit on the full development pool $\rightarrow$ one held-out test evaluation (shaded bands = 95% example-level bootstrap CI). No PGD-10 was run; pixel-space FGSM applies only to vision benchmarks.

**Plot Selection Policy (Zero Omissions & Zero Cherry-Picking):** Main figures cover **all 6 datasets, all 9 losses, all 5 noise rates, and all 5 FGSM $\varepsilon$ values** in multi-panel curves with **zero omitted curves** and non-overlapping right-side direct labels showing exact final accuracy and color mapping. Constant-class collapses ($\ge 99\%$ predictions in one class, verified from `class_error_analysis.csv`) remain **fully plotted** and are annotated with `‡` and hollow circle rings so viewers can inspect every trajectory transparently.

---

## Table 1: SDIV $(\beta, \lambda)$ Tuning Surface — 5-Fold CV Validation Accuracy (%)

| β | PathMNIST λ=-0.8 | PathMNIST λ=-0.4 | PathMNIST λ=0 | PathMNIST λ=0.2 | DermaMNIST λ=-0.8 | DermaMNIST λ=-0.4 | DermaMNIST λ=0 | DermaMNIST λ=0.2 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.02 | 89.36 | 91.28 | 91.35 | – | 66.98 | 71.07 | 71.61 | – |
| 0.05 | 90.69 | 89.47 | 91.35 | – | 68.23 | 70.94 | 71.49 | – |
| 0.1 | 91.02 | 92.05 | 92.03 | – | 67.86 | 71.43 | 71.44 | – |
| 0.2 | 92.20 | **93.45** | 92.18 | 92.41 | 70.33 | 71.26 | 71.59 | <u>71.83</u> |
| 0.5 | 92.45 | 92.10 | <u>93.19</u> | 92.56 | 71.39 | 71.34 | **72.01** | 71.46 |

---

## Table 2: Clean-Label Held-Out Test Accuracy (%) — Vision Benchmarks

| Loss | MNIST | CIFAR-10 | DermaMNIST | PathMNIST |
| --- | ---: | ---: | ---: | ---: |
| CCE | **98.36** | 56.02 | 71.87 | 82.08 |
| MAE | 96.99 | 44.77 | 66.88‡ | 83.64 |
| GCE | 97.75 | 52.66 | 66.88‡ | 83.50 |
| TruncGCE | 97.90 | 50.08 | 71.57 | 82.12 |
| SCE | 97.64 | 50.66 | 68.38 | <u>84.54</u> |
| TDPD-CCE | <u>98.29</u> | <u>56.65</u> | <u>72.02</u> | **84.97** |
| TSCCE | 89.30 | 54.56 | 70.77 | 80.11 |
| FCL | 98.18 | 54.88 | 71.32 | 82.77 |
| SDIV (ours) | 98.08 | **57.04** | **72.12** | 83.89 |

---

## Table 3: Clean-Label Held-Out Test Accuracy (%) — NLP Benchmarks

| Loss | Emotion | PubMedQA |
| --- | ---: | ---: |
| CCE | 93.25 | 48.00 |
| MAE | 92.70 | 55.33‡ |
| GCE | 92.95 | 48.67 |
| TruncGCE | 92.60 | <u>52.00</u> |
| SCE | 92.80 | 54.67‡ |
| TDPD-CCE | **93.75** | 49.33 |
| TSCCE | 91.20 | **54.00** |
| FCL | 93.00 | 48.00 |
| SDIV (ours) | <u>93.50</u> | 48.67 |

---

## Table 4: Category B Summary — Uniform Label Noise (0%–40%, All 6 Datasets, 30 Cells)

| Loss | Mean Acc (%) | 40% Noise Acc (%) | Mean Macro-F1 (%) | Mean Acc Rank ↓ | Mean F1 Rank ↓ | Worst Rank ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| CCE | 73.99 | 71.54 | 64.27 | 4.23 | 3.60 | <u>8.5</u> |
| MAE‡ | 71.43 | 69.09 | 52.36 | 7.23 | 8.45 | 9.0 |
| GCE‡ | 72.94 | <u>73.28</u> | 60.35 | 5.20 | 5.38 | 9.0 |
| TruncGCE | 72.58 | 72.33 | 62.69 | 5.57 | 4.63 | 9.0 |
| SCE‡ | 73.02 | 72.59 | 58.31 | 5.88 | 6.73 | 9.0 |
| TDPD-CCE | <u>74.12</u> | 71.66 | **64.54** | <u>3.72</u> | <u>3.28</u> | 9.0 |
| TSCCE | 73.12 | 69.28 | 60.98 | 5.67 | 5.83 | 9.0 |
| FCL | 73.79 | **73.43** | 63.04 | 4.20 | 4.17 | 9.0 |
| SDIV (ours) | **74.45** | 72.98 | <u>64.44</u> | **3.30** | **2.92** | **7.0** |

Full 6-dataset × 5-rate grid: [`tables/table4b_uniform_noise_full_grid.csv`](tables/table4b_uniform_noise_full_grid.csv).

---

## Table 5: Category C Summary — Pure FGSM Perturbations (0% Label Noise, 4 Vision Datasets, 16 Cells)

| Loss | Mean FGSM Acc (%) | ε=8/255 Acc (%) | Mean Macro-F1 (%) | Mean Acc Rank ↓ | Mean F1 Rank ↓ | Worst Rank ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| CCE | 41.90 | 25.96 | 34.15 | 7.19 | 6.06 | 9.0 |
| MAE‡ | **53.33** | **42.00** | **37.41** | <u>3.19</u> | 4.62 | 8.0 |
| GCE‡ | 49.62 | 36.91 | 34.77 | 4.50 | 5.56 | 9.0 |
| TruncGCE | 47.81 | 34.77 | 36.60 | 5.38 | 4.50 | 9.0 |
| SCE | 50.23 | 38.95 | <u>36.99</u> | 3.69 | **3.62** | <u>7.0</u> |
| TDPD-CCE | 42.84 | 27.25 | 34.50 | 6.69 | 5.81 | 9.0 |
| TSCCE | 45.50 | 29.89 | 33.36 | 6.12 | 6.44 | 9.0 |
| FCL | 45.99 | 30.98 | 36.40 | 5.44 | 4.25 | <u>7.0</u> |
| SDIV (ours)‡ | <u>50.96</u> | <u>40.34</u> | 35.54 | **2.81** | <u>4.12</u> | **6.0** |

Full 4-dataset × 5-epsilon grid: [`tables/table5b_pure_fgsm_full_grid.csv`](tables/table5b_pure_fgsm_full_grid.csv).

---

## Figure 1: Held-Out Test Accuracy (%) Under Uniform Label Noise

All 9 losses plotted (zero omissions). Constant-class flagged (`‡`, hollow ring) — Vision: `{'MNIST': [], 'CIFAR-10': [], 'DermaMNIST': ['MAE', 'GCE', 'SCE'], 'PathMNIST': []}`; NLP: `{'Emotion': [], 'PubMedQA': ['MAE', 'SCE']}`.

![Figure 1: Vision Uniform Label Noise](figures/fig1_uniform_noise_vision.png)

![Figure 1b: NLP Uniform Label Noise](figures/fig1b_uniform_noise_nlp.png)

---

## Figure 2: Held-Out Test Accuracy (%) Under Pure FGSM Perturbations (0% Label Noise)

All 9 losses plotted (zero omissions). Constant-class flagged (`‡`, hollow ring): `{'MNIST': [], 'CIFAR-10': [], 'DermaMNIST': ['MAE', 'GCE', 'SDIV (ours)'], 'PathMNIST': []}`.

![Figure 2: Pure FGSM Perturbations](figures/fig2_fgsm_vision.png)

---

## Figure 3: Empirical Semantic Tube Visualization (inspired by `arXiv:2602.22617`)

Normalized accuracy-retention trajectories $A(s)/A(0)$ across increasing corruption strength $s$, highlighting SDIV's empirical tubular neighborhood ($\pm 1$ cross-dataset SE) against the baseline min–max envelope, plus a 2D cross-regime rank map (Uniform Noise vs. Pure FGSM). All 9 losses plotted with zero omissions.

![Figure 3: Empirical Semantic Tube](figures/fig3_semantic_tube.png)

---

## Appendix Table 6: Validation-Selected SDIV $(\beta^*, \lambda^*)$ Hyperparameters

| Dataset | Clean | Noise 10% | Noise 20% | Noise 30% | Noise 40% |
| --- | ---: | ---: | ---: | ---: | ---: |
| MNIST | (0.2, 0.2) | (0.02, -0.4) | (0.05, -0.4) | (0.02, -0.4) | (0.1, -0.8) |
| CIFAR-10 | (0.2, 0) | (0.02, -0.4) | (0.02, 0) | (0.2, -0.4) | (0.1, -0.4) |
| DermaMNIST | (0.5, 0) | (0.2, 0) | (0.02, -0.4) | (0.2, -0.4) | (0.1, -0.8) |
| PathMNIST | (0.2, -0.4) | (0.05, 0) | (0.2, -0.4) | (0.2, -0.4) | (0.2, -0.4) |
| Emotion | (0.02, 0) | (0.1, -0.4) | (0.5, -0.8) | (0.05, -0.4) | (0.05, -0.8) |
| PubMedQA | (0.5, -0.8) | (0.02, -0.8) | (0.2, 0.2) | (0.5, 0.2) | (0.02, -0.8) |

Per-epsilon FGSM hyperparameters and SEs: [`tables/table6_selected_hyperparams.csv`](tables/table6_selected_hyperparams.csv).
