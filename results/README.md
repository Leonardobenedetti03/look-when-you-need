# Results

Everything here was produced by the code in this repository and committed as it came out. Steps 1 to 3 of the main
README ran on the Bocconi cluster, and the SLURM log of each run sits next to its outputs. The log messages are in
Italian, as they were when the runs were made.

## Folders

- `nested_cv/report_n38_cal/`: the run in the report (`scripts/03_nested_cv.py` with
  `configs/gate_v2_n38_cal.yaml`, job 773282).
- `nested_cv/reliability_fix_n38_rel/`: the same run without the change in calibration (job 773281). Not in the
  report.
- `nested_cv/preregistered_772601/`: the run we planned in advance, before we found the leak in the class-reliability
  feature. Not in the report.
- `report/`: made from `nested_cv/report_n38_cal/` by scripts 05, 06 and 07. Figures 2 and 3 of the report (PDF and
  PNG) with the numbers behind each one as CSV, Tables 1, 2 and 3 as CSV and as `tables.md` (rounded as in the
  report), and `residual_errors.md`, the takes the cascade still gets wrong.
- `features/official_v2/`: what we kept of step 1 (`scripts/01_extract_features.py`). The report uses it for the
  labels and to know which takes CamFormer was pre-trained on.
  - `heads/camformer/` and `heads/egovlp/`: `predictions.csv` (one row per take of train and val, with split,
    session, label, prediction and class probabilities), `sealed/predictions.csv` (the same for our test half),
    `metrics.json` and `folds.csv`. Together the two prediction files list all 1,273 takes of our subset.
  - `index/summary.json`: takes and sessions by split and class.
  - `check.json` and `metrics_summary.json`: the pre-registered check on CamFormer and the accuracy of both heads.
- `features/input_variant_selection/`: how we chose the pose convention and the number of windows (6 candidates,
  validation split).
- `first_evaluation_official_split/`: our first evaluation, on the official split, made with the first pipeline. Its
  code is in the tag `archive/development`, and its subfolders keep the names of that pipeline's stages (`45_cache`,
  `50_gate`, `53_analysis`). Not in the report, apart from the GMAC values of step 2, which come from
  `50_gate/seed0_hz20/main/operating_point.csv`.
- `first_evaluation_vs_nested_cv.md`: a summary we wrote on 18 November 2026 comparing the first evaluation with
  the pre-registered nested run (`preregistered_772601`). Not in the report.

## Files of the report run

In `metrics.csv`, `cost_vs_egovlp.csv`, `procedural.csv` and `cost_sensitivity.csv`, each row is one subset, system,
rule and parameter. The main result is the row with `subset = pretrain_unseen`, `system = thr_maxprob`,
`rule = cost`, `param = 0.05`. The names are explained at the end of the main README.

| File | What it has | Used in |
|---|---|---|
| `summary.json` | the main result in one place | abstract, 5.2 |
| `models.csv` | accuracy and errors of CamFormer alone and EgoVLP alone, per subset | Tab. 1, 3.4, 4 |
| `metrics.csv` | accuracy with 95% CI, balanced accuracy, share sent to EgoVLP, errors left | Tab. 1, Tab. 2, 5.2 |
| `cost_vs_egovlp.csv` | GMAC per take, % of EgoVLP's compute, speed-up | Tab. 1, 5.2 |
| `auc.csv` | AUROC of each gate at spotting CamFormer's errors | Tab. 2 |
| `curves.csv` | accuracy at every share of takes sent to EgoVLP, ranking by calibrated risk | Tab. 2, Fig. 2 |
| `comparisons.csv` | paired differences between gates, with Holm-corrected p-values | Tab. 2, 5.3 |
| `procedural.csv` | takes predicted as procedural that stay on CamFormer | 5.3 |
| `importance.csv` | gate coefficients and LightGBM split gains, one row per fold and feature | 5.4 |
| `calibration.csv` | predicted risk against observed error rate, in bins | 5.5, Fig. 3 |
| `thresholds.csv` | the calibrator and the threshold of every rule, one row per fold, gate and rule | 5.5 |
| `takes.csv.gz` | one row per take and repeat: both predictions, gate scores and risks | Tab. 3, 5.2 |
| `outer_folds.csv`, `heads.csv` | fold of each take; settings of the heads in each fold | 5.1 |
| `cost_sensitivity.csv` | cost with an extra per-window cost added (zero in this run) | not used |
| `config.yaml`, `job_773282.out` | the config that was actually used and the SLURM log | |

Compute appears in two forms. `cost_frac_of_egovlp_only` (in `cost_vs_egovlp.csv`) is a share of running EgoVLP
alone, as in the report. `cost_frac_L1` (in `metrics.csv`) is a share of a cascade that always escalates, CamFormer
plus EgoVLP, so it is slightly lower.

The other two runs in `nested_cv/` contain the same files.

To check the numbers of the report against these files: `python scripts/04_check_report_numbers.py`.
