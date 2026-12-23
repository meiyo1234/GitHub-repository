# Athlete-disjoint evaluation of uncertainty-aware temporal models for classifying injury-labelled days in competitive runners’ training logs

This repository evaluates whether disagreement among temporal models helps identify difficult records at comparable predicted risk. The outcome is a supplied event-day label following a training history. The data do not establish clinical onset or prospective warning performance.

## Dataset

Download the [competitive runners’ training histories](https://doi.org/10.34894/UWU9PV) described by [Lövdal et al.](https://doi.org/10.1123/ijspp.2020-0518). Keep the original file names and contents.

- `day_approach_maskedID_timeseries.csv`
- `week_approach_maskedID_timeseries.csv`

The program searches the input directory recursively for these files or ZIP archives containing them. Full runs validate input hashes, keys, label agreement and cohort counts. The matched cohort contains 42,680 records from 74 athletes and 575 positive labels. The repository excludes the dataset and individual predictions.

## Run on Kaggle

Import `analysis.ipynb`, attach both files or their ZIP as input, select a GPU if available and run the single code cell. Keep `SMOKE = False` for the full experiment. The default paths are `/kaggle/input` and `/kaggle/working`. The notebook and script contain the same code. Run either one.

## Run locally

Use a fresh Python environment. The recorded experiment used Linux, Python 3.13.16 and PyTorch 2.11.0+cu130 with CUDA 13.0. Install a PyTorch build suitable for your hardware. The requirements file pins the recorded package versions where available and leaves threadpoolctl unpinned because its version was not logged. CPU execution is supported. Differences in libraries, devices and nondeterministic operations can affect numerical results.

Place the two files in `data/`. From the repository directory on Linux or macOS run

```bash
python -m pip install -r requirements.txt
RUNNER_INPUT="$PWD/data" RUNNER_WORK="$PWD/outputs" python analysis.py
```

Keep assertions enabled. Use a fresh output directory for each experiment because the two final ZIP names are reused. For a short software check, set `SMOKE = True` in the selected entry point. This changes the evaluation settings and prefixes the archive names with `SMOKE_`. Exclude those estimates from scientific reporting.

## Evaluation

- Five repetitions of five outer folds separate athletes used for fitting, early stopping, calibration and testing. Every runner contributes test records once per repetition.
- The daily-load model encodes all seven days. It compares days 6–7 with days 1–3. The extended-window variant compares days 4–7 with days 1–3.
- The primary ensemble averages probabilities from seeds 11, 22 and 33. The five-member analysis adds 44 and 55. Each model is recalibrated separately.
- Average precision is the primary ranking metric. The analysis uses 2,000 paired athlete bootstrap resamples conditional on the fitted models. Selective classification uses controls matched within fold and calibrated risk decile.
- Separate historical-feature diagnostics examine observation spacing. The primary models exclude date indices, athlete identifiers and records outside the supplied windows.

## Outputs

| Archive | Contents |
| --- | --- |
| `SUMMARY_RESULTS.zip` | Metrics, model settings, calibration, uncertainty and sensitivity analyses, figures and run documentation |
| `FULL_RESULTS.zip` | Summary files, trained models, athlete mappings, predictions, detailed draws and publication figures |

Each archive includes a manifest with file sizes and SHA-256 digests. The program validates both archives before reporting completion. Check `repeat_summary.csv` for pooled estimates and `fold_summary.csv` for variation across folds. The full archive includes participant-level material. Keep it private unless redistribution is authorized. Check all outputs for identifiers and local paths before sharing.
