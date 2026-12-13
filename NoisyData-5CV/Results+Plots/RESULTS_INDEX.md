# Noise + FGSM CV5 results index

This directory contains outputs from the run recorded in `run_manifest.json`.
The held-out test set was not used to select SDIV hyperparameters.

## Protocol

- Datasets: mnist, cifar10, pathmnist, dermamnist, emotion, pubmedqa.
- Training-label noise rates: 0%, 10%, 20%, 30%, 40%.
- FGSM epsilon: 0/255, 1/255, 2/255, 4/255, 8/255 (image datasets only).
- Five-fold stratified validation; final refit on development data; one held-out test evaluation.
- Test uncertainty is example-level bootstrap SE/95% percentile CI conditional on the fitted model; it is not between-seed SE.
- No PGD was run. Pixel-space FGSM does not apply to Emotion or PubMedQA.

## Main files

- `all_datasets_noise_fgsm_cv.xlsx`: combined workbook (CV summaries, final test metrics, FGSM metrics, error analysis, and SDIV-vs-baselines comparison).
- `all_datasets_cv5_noise_validation.csv`: per-fold-aggregated validation results.
- `all_datasets_cv5_noise_selected.csv`: SDIV validation selection at each noise rate.
- `all_datasets_cv5_fgsm_validation.csv`: fold validation FGSM grid (image datasets).
- `all_datasets_cv5_fgsm_selected.csv`: SDIV validation selection at each noise-rate/epsilon pair.
- `all_datasets_final_noise_test_metrics.csv`: held-out test accuracy after noisy-label training.
- `all_datasets_final_fgsm_test_metrics.csv`: held-out FGSM test accuracy.
- `all_datasets_class_error_analysis.csv`: class-level error counts and rates.
- `all_datasets_error_analysis_summary.csv`: macro/worst-class error and top confusion pairs.
- `all_datasets_sdiv_vs_baselines.csv`: SDIV accuracy gain and relative error reduction vs. CCE and best baseline.
- `validation_fgsm_heatmaps/`: SDIV beta/lambda validation heatmaps per noise rate and epsilon.
- `<dataset>/`: validation curves and per-dataset CSVs; `final/<dataset>/`: vertical bar plots, overlaid/faceted line plots, FGSM bar plots, confusion matrices, class error heatmaps, predictions, and CSVs.
- `logs/`: individual fold, shard, and final-refit worker logs.

## Completeness

Confirm `run_manifest.json` has `status: complete` and inspect the per-dataset CSVs for exact values before making claims.
