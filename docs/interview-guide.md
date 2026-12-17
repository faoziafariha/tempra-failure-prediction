# Interview walkthrough

## A truthful 60-second introduction

"This is an independent TEMPRA-inspired task-failure prediction prototype. Resource patterns go through causal dilated convolutions; aligned scheduler events go through a GRU. I combine both representations and use temporal attention to produce a failure score. The project includes chronological group splits, a baseline, inference and a dashboard. The demonstration uses synthetic data. Recovery suggestions are decision support; no infrastructure actions were executed."

Adjust the first-person wording to describe your actual reviewed contribution. Do not say you reproduced the Google Trace result or invented the source concept.

## Five-minute demonstration

1. Run the README setup, tests and training command.
2. Open `runs/demo/metrics.json`. Explain test prevalence, confusion matrix, failure recall, average precision, and the baseline result. If the baseline wins, say so and explain that neural complexity must be justified by evidence.
3. Launch `streamlit run app.py`. Select a synthetic task and explain resource history, event tokens, risk estimate and the displayed synthetic outcome.
4. Explain that attention highlights model weighting and does not establish the cause of failure. Point out that threshold recommendations never execute actions.
5. Open `tests/test_core.py` to show the causal-convolution test, grouping checks and train/save/reload/predict test.

## Questions to prepare

**Why a TCN and GRU?** The TCN learns local patterns in continuous resource measurements with dilated receptive fields; the GRU tracks event transitions. These are plausible architectural choices whose value requires ablation evidence.

**Why attention?** It allows different observed time steps to contribute different weights to the final representation. Its presence alone does not prove improved performance or explainability.

**How do you prevent leakage?** No terminal input tokens; windows end before prediction; related groups cannot cross partitions; training-only scaling; chronological boundaries with horizon purging; validation-only model and binary-threshold selection. Upstream label construction still needs review.

**Why isn't 97% accuracy enough?** A majority-class classifier can look strong on imbalanced data. Discuss failure prevalence, recall, precision, average precision, false-alarm costs, calibration and confidence intervals. The project's 97.04% source claim remains unverified.

**Are these probabilities calibrated?** No calibration claim is supported. Sigmoid and weighted loss do not ensure calibration. A future evaluation could fit a calibration transform on held-out validation data and report reliability curves and Brier score.

**Why not automatically isolate a node?** Task risk is insufficient evidence of node failure, and isolation can disrupt healthy work. A real controller needs corroborating signals, feasibility checks, action permissions, cooldowns and policy evaluation.

**What's missing for a research reproduction?** The actual TEMPRA paper and implementation details, verified Google trace extraction, labels, original split protocol, matched baselines, multiple seeds and uncertainty estimates.

## Publish on GitHub

Create an empty repository named `tempra-failure-prediction` in your GitHub account. From this project folder, replace `YOUR_USERNAME` below:

```bash
git init -b main
git add .
git commit -m "Add TEMPRA failure prediction prototype"
git remote add origin https://github.com/YOUR_USERNAME/tempra-failure-prediction.git
git push -u origin main
```

Project repository: https://github.com/faoziafariha/tempra-failure-prediction. The commands above are a template for publishing a separate copy; this repository already has its own remote after upload.

Review code and results before sharing. `runs/`, private trace data, checkpoints and environment files are ignored. The source PDFs and Google data are not bundled; third-party material retains its own license terms.
