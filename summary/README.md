# Experimental Summary — Robust Neural Classifiers (`SDIV`)

This folder consolidates all **verified 5-fold cross-validation + held-out test results** from `../NoisyData-5CV/` for *No Unique Minimizer, No Problem: On the Consistency of Robust Neural Classifiers* (`arXiv:2608.08489`).

* **Overleaf-ready LaTeX tables (`booktabs`):** [`tables/`](tables/)
* **Publication figures (300 DPI `.png`):** [`figures/`](figures/)

---

## Protocol & Integrity Notes

* **Benchmarks (6 total):**
  * **Vision (4, patch-based ViT encoder):** MNIST (`28×28`, `7×7` patches, `n=10,000`, 10 classes, 11.35% majority class), CIFAR-10 (`28×28`, `7×7` patches, `n=10,000`, 10 classes, 10.00% maj.), DermaMNIST (`64×64`, `8×8` patches, `n=2,005`, 7 classes, **66.88% maj.**), PathMNIST (`64×64`, `8×8` patches, `n=7,180`, 9 classes, 18.64% maj.).
  * **NLP (2, `bert-base-uncased`):** Emotion (`n=2,000`, 6 classes, 34.75% maj.), PubMedQA (`n=150`, 3 classes, **55.33% maj.**).
* **Losses compared (9 total, zero omissions):** `CCE`, `MAE`, `GCE`, `TruncGCE`, `SCE`, `TDPD-CCE`, `TSCCE`, `FCL`, and `SDIV (ours)`.
* **Zero test-set leakage:** Each official development pool is split into 5 stratified folds while holding out the official test set.
  * **Uniform label noise (all 6 datasets, $\eta \in \{0,10,20,30,40\}\%$):** Noise is injected into training labels only; validation and test labels stay clean. `SDIV` $(\beta^*, \lambda^*)$ is selected separately per $(\text{dataset}, \eta)$ by 5-fold mean validation accuracy over the 17 valid pairs satisfying $\beta - \lambda(1-\beta) > 0$.
  * **Pure pixel-space $L_\infty$ FGSM (4 vision datasets only, $\eta=0\%$, $\varepsilon \in \{0,1,2,4,8\}/255$):** Untargeted perturbations computed on `[0,1]` pixels using `CCE` gradients uniformly across all losses. **No PGD was run.** `SDIV` $(\beta^*, \lambda^*)$ is selected separately per $(\text{dataset}, \eta, \varepsilon)$ by 5-fold mean FGSM validation accuracy.
* **Final evaluation & uncertainty:** One full-development refit per method, evaluated once on the held-out test set. Error bars and shaded bands in the figures depict **exact 95% example-level percentile bootstrap CIs** (4,000 resamples) conditional on a single fitted model (not between-seed variance).
* **Collapse disclosure (`‡`):** All 9 losses are plotted without omission in every figure. Any cell with **$\ge 99\%$ single-class predictions** (verified from `class_error_analysis.csv`) is explicitly marked with `‡` (hatched bars or hollow circle rings).
* **Unified source:** All tables and figures come from a single completed run (`NoisyData-5CV`, where $\eta=0\%$ matches `FGSM(η=0%, ε=0)` identically). Note that the separate archived `CleanData-5CV/` run used a different run signature and differs on 43/54 clean cells.

---

## High-Level Takeaway Across All Regimes

| Regime | Cells | `SDIV` Mean Acc | `SDIV` Mean Macro-F1 | `SDIV` Mean Acc Rank ↓ | `SDIV` Mean F1 Rank ↓ | `SDIV` Worst Rank ↓ | `SDIV` vs `CCE` | Key Caveat |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| **Clean ($\eta=0\%$)** | 6 | 75.55% (#2) | 66.11% (#2) | 2.92 (#2) | 2.67 (#2) | 6.5 | **5/6** | `TDPD-CCE` narrowly leads (75.84%, rank 2.17); `PubMedQA` has $n=150$ |
| **Uniform Noise (10%–40%)** | 24 | **74.18% (#1)** | **64.02% (#1)** | **3.40 (#1)** | **2.98 (#1)** | **7.0 (#1)** | **15/24** | Trails `TruncGCE`/`FCL`/`CCE` at heavy noise on PathMNIST & DermaMNIST |
| **All Noise (0%–40%)** | 30 | **74.45% (#1)** | 64.44% (#2) | **3.30 (#1)** | **2.92 (#1)** | **7.0 (#1)** | **20/30** | `TDPD-CCE` edges mean Macro-F1 (64.54% vs 64.44%) |
| **Pure FGSM (all 4 vision)** | 16 | 50.96% (#2) | 35.54% (#5) | **2.81 (#1)** | 4.12 (#2) | **6.0 (#1)** | — | `MAE‡`, `GCE‡`, `SDIV‡` all collapse on DermaMNIST ($\varepsilon \ge 1/255$) |
| **Pure FGSM (no DermaMNIST)** | 12 | 45.66% (#3) | 43.57% (#3) | **3.08 (#1)** | **3.17 (#1)** | **6.0 (#1)** | **11/12** | All losses degrade severely at $\varepsilon=8/255$ on CIFAR-10 & PathMNIST |

No single loss wins every cell, and specialist baselines win specific settings. Across the full suite, **`SDIV` provides the strongest overall cross-regime balance**: close second on clean labels with zero collapses, **#1 across all five summary metrics under uniform label noise (10%–40%)**, and **#1 in mean accuracy rank, Macro-F1 rank, and worst-case rank under non-collapsed FGSM**.

---

## Clean-Label Results ($\eta = 0\%$)

### Figure 0: Clean-Label `SDIV` $(\beta, \lambda)$ 5-Fold CV Validation Accuracy Heatmaps (All 6 Datasets)

Zero test-set leakage; gray `n/a` cells violate $\beta - \lambda(1-\beta) > 0$; red-boxed `★` marks the CV-selected $(\beta^*, \lambda^*)$. On the five larger benchmarks, $\lambda \in \{-0.4, 0, 0.2\}$ consistently outperforms $(\beta, \lambda)=(0.02, -0.8)$. On **PubMedQA**, the entire 17-point grid is nearly flat around the 55.33% majority-class rate (`55.18%–55.88%`).

![Clean-Label SDIV Tuning Heatmaps](figures/fig0_clean_sdiv_heatmaps.png)

### Table 1: `SDIV` $(\beta, \lambda)$ Clean Validation Surface — PathMNIST & DermaMNIST ([`table1_sdiv_tuning_surface.tex`](tables/table1_sdiv_tuning_surface.tex))

| $\beta$ | PathMNIST $\lambda=-0.8$ | PathMNIST $\lambda=-0.4$ | PathMNIST $\lambda=0$ | PathMNIST $\lambda=0.2$ | DermaMNIST $\lambda=-0.8$ | DermaMNIST $\lambda=-0.4$ | DermaMNIST $\lambda=0$ | DermaMNIST $\lambda=0.2$ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.02 | 89.36 | 91.28 | 91.35 | -- | 66.98 | 71.07 | 71.61 | -- |
| 0.05 | 90.69 | 89.47 | 91.35 | -- | 68.23 | 70.94 | 71.49 | -- |
| 0.1 | 91.02 | 92.05 | 92.03 | -- | 67.86 | 71.43 | 71.44 | -- |
| 0.2 | 92.20 | **93.45** | 92.18 | 92.41 | 70.33 | 71.26 | 71.59 | <u>71.83</u> |
| 0.5 | 92.45 | 92.10 | <u>93.19</u> | 92.56 | 71.39 | 71.34 | **72.01** | 71.46 |

### Table 2: Clean-Label Held-Out Test Accuracy (%) — Vision ([`table2_clean_vision.tex`](tables/table2_clean_vision.tex))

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
| **SDIV (ours)** | 98.08 | **57.04** | **72.12** | 83.89 |

### Table 3: Clean-Label Held-Out Test Accuracy (%) — NLP ([`table3_clean_nlp.tex`](tables/table3_clean_nlp.tex))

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
| **SDIV (ours)** | <u>93.50</u> | 48.67 |

### Figure 0b & 0c: Clean-Label Test Accuracy (with 95% CI & Majority Baseline) and Macro-F1

![Clean-Label Test Accuracy](figures/fig0b_clean_test_accuracy.png)

![Clean-Label Test Macro-F1](figures/fig0c_clean_test_macro_f1.png)

### Clean-Data Dataset-by-Dataset Breakdown

* **Where `SDIV` leads:** **CIFAR-10** (#1 acc `57.04%`, #1 F1 `56.93%`; `+1.02 pp` vs `CCE`); **DermaMNIST** (#1 acc `72.12%`, #3 F1 `39.87%` behind `CCE` `42.33%` & `TDPD-CCE` `41.32%`; `MAE‡`/`GCE‡` collapse to `66.88%` acc / `11.45%` F1).
* **Where `SDIV` is strongly competitive:** **Emotion** (#2 acc `93.50%`, #2 F1 `88.90%`, behind `TDPD-CCE` `93.75%`); **PathMNIST** (#3 acc `83.89%`, #3 F1 `78.60%`, `+1.81 pp` vs `CCE`, behind `TDPD-CCE` `84.97%` & `SCE` `84.54%`).
* **Where `SDIV` trails slightly or struggles:** **MNIST** (#4 acc `98.08%`, `-0.28 pp` vs `CCE` `98.36%`; top 7 losses lie within `0.72 pp`); **PubMedQA** (`n=150`: #6 raw acc `48.67%`, below the `55.33%` majority-class prevalence, matching `GCE` and slightly ahead of `CCE`/`FCL` `48.00%`; rises to **#3 Macro-F1 `34.27%`** while `MAE‡` & `SCE‡` collapse to `23.75%/23.56%` F1).

---

## Uniform Label-Noise Results ($\eta = 0\%$–$40\%$)

### Table 4: Uniform Label-Noise Summary — All 6 Benchmarks, 30 Cells ([`table4_uniform_noise_summary.tex`](tables/table4_uniform_noise_summary.tex))

`‡` marks losses with at least one $\ge 99\%$ constant-class cell (`DermaMNIST`: `MAE`, `GCE`, `SCE`; `PubMedQA`: `MAE`, `SCE`).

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
| **SDIV (ours)** | **74.45** | 72.98 | <u>64.44</u> | **3.30** | **2.92** | **7.0** |

* **Noisy-only check (24 cells, $\eta \in \{10,20,30,40\}\%$):** `SDIV` ranks **#1 on all five summary metrics** — Mean Acc `74.18%`, Mean Macro-F1 `64.02%`, Mean Acc Rank `3.40`, Mean F1 Rank `2.98`, Worst Rank `7.0`.

### Figures 1, 1b & 1c: Full Noise Trajectories and Head-to-Head Accuracy Gaps

![Figure 1: Vision Uniform Label Noise](figures/fig1_uniform_noise_vision.png)

![Figure 1b: NLP Uniform Label Noise](figures/fig1b_uniform_noise_nlp.png)

![Figure 1c: SDIV Accuracy Gap vs CCE and Best Non-Collapsed Baseline](figures/fig1c_sdiv_delta_clean_and_noise.png)

### Noisy-Data Dataset-by-Dataset Breakdown

* **MNIST (beats `CCE` 4/5):** Outperforms `CCE` at every noisy rate (`+0.28` to `+1.06 pp`; #1 overall at 30%: `97.22%`; #2 at 40%: `96.84%` behind `GCE` `97.13%`).
* **CIFAR-10 (beats `CCE` 3/5):** Top-tier throughout (#1 at 0% `57.04%` & 30% `52.04%`; #2 at 10% `55.27%`; tied `CCE` at 20%; #5 at 40% `48.67%` vs `TDPD-CCE` `49.42%`).
* **Emotion (beats `CCE` 4/5):** Slight dip at 10% (`-0.30 pp`), strong recovery at 20% (#2 `92.65%`) and 40% (#2 `90.85%`, `+1.90 pp` vs `CCE`; within `0.10 pp` of `GCE`).
* **DermaMNIST (beats `CCE` 3/5):** Strong at low/moderate noise (`72.12%` #1 at 0%, `72.52%` #2 at 10%, `72.62%` #1 at 20%), weaker at 30% (`68.83%`, `-2.29 pp` vs `CCE`) and 40% (`68.23%`, `-1.55 pp` vs `CCE`). `MAE‡` stays flat at `66.88%`; `GCE‡`/`SCE‡` collapse at 30%.
* **PathMNIST (beats `CCE` 2/5 — main noisy weakness):** Ahead of `CCE` at 0% (`+1.81 pp`) and 10% (`+0.86 pp`), but trails `FCL` (10%–20%), `CCE` (30%), and `TruncGCE` at 40% (`81.96%` #7 vs `85.00%`).
* **PubMedQA (beats `CCE` 4/5 — high $n=150$ variance):** Beats `CCE` at 0%, 10%, 20%, and 40% (`+8.67 pp`), trails only at 30% (`-1.33 pp`); `TSCCE` leads non-collapsed accuracy at 0%–30% and `GCE` at 40%. `MAE‡` (all rates) and `SCE‡` (0%, 10%) collapse to class 0.

---

## Pure FGSM Adversarial Robustness ($\eta = 0\%$, Vision Only)

### Table 5: Pure FGSM Summary — All 4 Vision Benchmarks, 16 Cells ([`table5_pure_fgsm_summary.tex`](tables/table5_pure_fgsm_summary.tex))

`‡` marks **100% constant-class collapse (class 5)** on DermaMNIST across $\varepsilon \in \{1,2,4,8\}/255$ (`MAE`, `GCE`, and `SDIV` at $(\beta^*, \lambda^*)=(0.02,-0.8)$), which inflates raw accuracy (`66.88%`) relative to Macro-F1 (`11.45%`).

| Loss | Mean FGSM Acc (%) | $\varepsilon=8/255$ Acc (%) | Mean Macro-F1 (%) | Mean Acc Rank ↓ | Mean F1 Rank ↓ | Worst Rank ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| CCE | 41.90 | 25.96 | 34.15 | 7.19 | 6.06 | 9.0 |
| MAE‡ | **53.33** | **42.00** | **37.41** | <u>3.19</u> | 4.62 | 8.0 |
| GCE‡ | 49.62 | 36.91 | 34.77 | 4.50 | 5.56 | 9.0 |
| TruncGCE | 47.81 | 34.77 | 36.60 | 5.38 | 4.50 | 9.0 |
| SCE | 50.23 | 38.95 | <u>36.99</u> | 3.69 | **3.62** | <u>7.0</u> |
| TDPD-CCE | 42.84 | 27.25 | 34.50 | 6.69 | 5.81 | 9.0 |
| TSCCE | 45.50 | 29.89 | 33.36 | 6.12 | 6.44 | 9.0 |
| FCL | 45.99 | 30.98 | 36.40 | 5.44 | 4.25 | <u>7.0</u> |
| **SDIV (ours)‡** | <u>50.96</u> | <u>40.34</u> | 35.54 | **2.81** | <u>4.12</u> | **6.0** |

### Table 5c: Sensitivity Check Excluding DermaMNIST — 12 Non-Collapsed Cells ([`table5c_pure_fgsm_no_derma_summary.tex`](tables/table5c_pure_fgsm_no_derma_summary.tex))

Across MNIST, CIFAR-10, and PathMNIST (zero constant-class collapses), `SDIV` beats `CCE` in **11/12 cells** and ranks **#1 in mean accuracy rank, Macro-F1 rank, and worst-case rank**:

| Loss | Mean FGSM Acc (%) | $\varepsilon=8/255$ Acc (%) | Mean Macro-F1 (%) | Mean Acc Rank ↓ | Mean F1 Rank ↓ | Worst Rank ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| CCE | 41.55 | 26.63 | 40.28 | 6.58 | 6.58 | 9.0 |
| MAE | **48.81** | **33.71** | **46.06** | <u>3.58</u> | 3.83 | 8.0 |
| GCE | 43.87 | 26.92 | 42.54 | 5.33 | 5.08 | 9.0 |
| TruncGCE | 44.33 | 28.82 | 42.83 | 5.50 | 5.17 | 9.0 |
| SCE | <u>46.48</u> | <u>32.75</u> | <u>44.21</u> | <u>3.58</u> | <u>3.67</u> | <u>7.0</u> |
| TDPD-CCE | 42.28 | 27.54 | 40.89 | 6.25 | 6.00 | 9.0 |
| TSCCE | 43.08 | 26.85 | 40.20 | 6.00 | 6.33 | 9.0 |
| FCL | 43.81 | 28.47 | 42.07 | 5.08 | 5.17 | <u>7.0</u> |
| **SDIV (ours)** | 45.66 | 31.49 | 43.57 | **3.08** | **3.17** | **6.0** |

At $\varepsilon=8/255$, all 9 losses degrade severely on CIFAR-10 (`1.2%–8.4%`) and PathMNIST (`12.2%–22.0%`), confirming that robust losses alone do not replace explicit adversarial training.

### Figure 2: Pure FGSM Held-Out Test Accuracy

![Figure 2: Pure FGSM Perturbations](figures/fig2_fgsm_vision.png)

---

## Cross-Regime Retention & Rank Map

### Figure 3: Normalized Retention $A(s)/A(0)$ and Cross-Regime Mean Accuracy Rank Map

Caveats on raw retention curves:
* **Panel A (Vision noise, 40%):** `SDIV` retains `94.09%` (8th of 9, ahead of `TSCCE` `92.72%`).
* **Panel B (NLP noise, 40%):** Retention exceeds `100%` (`GCE` `105.77%`, `FCL` `103.65%`, `SDIV` `101.32%`) solely because PubMedQA (`n=150`) starts below its `55.33%` majority-class baseline at $\eta=0\%$.
* **Panel C (Vision FGSM, $\varepsilon=8/255$):** `SDIV`'s `48.73%` includes DermaMNIST constant-class collapse (`34.05%` excluding DermaMNIST, #3 behind `MAE` `39.34%` & `SCE` `36.31%`).
* **Panel D (Rank map):** Dashed arcs around `(1,1)` are illustrative visual distance guides, not theoretical bounds.

![Figure 3: Retention and Cross-Regime Rank Map](figures/fig3_semantic_tube.png)

---

## Table 6: Validation-Selected `SDIV` $(\beta^*, \lambda^*)$ Hyperparameters ([`table6_selected_hyperparams.tex`](tables/table6_selected_hyperparams.tex))

| Dataset | Clean | Noise 10% | Noise 20% | Noise 30% | Noise 40% |
| --- | ---: | ---: | ---: | ---: | ---: |
| MNIST | (0.2, 0.2) | (0.02, -0.4) | (0.05, -0.4) | (0.02, -0.4) | (0.1, -0.8) |
| CIFAR-10 | (0.2, 0) | (0.02, -0.4) | (0.02, 0) | (0.2, -0.4) | (0.1, -0.4) |
| DermaMNIST | (0.5, 0) | (0.2, 0) | (0.02, -0.4) | (0.2, -0.4) | (0.1, -0.8) |
| PathMNIST | (0.2, -0.4) | (0.05, 0) | (0.2, -0.4) | (0.2, -0.4) | (0.2, -0.4) |
| Emotion | (0.02, 0) | (0.1, -0.4) | (0.5, -0.8) | (0.05, -0.4) | (0.05, -0.8) |
| PubMedQA | (0.5, -0.8) | (0.02, -0.8) | (0.2, 0.2) | (0.5, 0.2) | (0.02, -0.8) |

Under pure FGSM, validation selection frequently favored $\lambda^*=-0.8$ at larger $\varepsilon$ — strong and non-collapsed on MNIST, CIFAR-10, and PathMNIST, but triggering the class-5 collapse documented above on imbalanced DermaMNIST.

---

## Directory Contents

* `tables/`: `table1_sdiv_tuning_surface.tex`, `table2_clean_vision.tex`, `table3_clean_nlp.tex`, `table4_uniform_noise_summary.tex`, `table5_pure_fgsm_summary.tex`, `table5c_pure_fgsm_no_derma_summary.tex`, `table6_selected_hyperparams.tex`
* `figures/`: `fig0_clean_sdiv_heatmaps.png`, `fig0b_clean_test_accuracy.png`, `fig0c_clean_test_macro_f1.png`, `fig1_uniform_noise_vision.png`, `fig1b_uniform_noise_nlp.png`, `fig1c_sdiv_delta_clean_and_noise.png`, `fig2_fgsm_vision.png`, `fig3_semantic_tube.png`
