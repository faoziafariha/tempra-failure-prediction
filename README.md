# TEMPRA

**Predict task failures from resource histories and task events, then provide operator recommendations.**

**[Try the public live demo](https://tempra-failure-prediction.vercel.app)** · [Browser demo and deployment guide](docs/web-demo.md)

The Vercel-hosted demo runs the trained synthetic model in your browser. Explore 100 task windows, inspect resource charts and attention, try custom JSON inputs, and download predictions. No login or Python setup is needed. Inputs stay in your browser.

An independent portfolio implementation of the architecture described in the project brief: causal temporal convolutions, a recurrent event encoder, stream fusion, temporal attention, and binary failure prediction. Includes a local dashboard, reproducible training, baseline comparison, leakage checks, and CI configuration.

> Status: synthetic demo implemented. Google Cluster Trace 2019 reproduction and recovery evaluation have **not** been performed. The brief's **97.04% accuracy** is an unverified user-supplied claim, not a result of this repository. No TEMPRA paper or original implementation was supplied. The attached BGP-Net paper concerns a different task and is not the source of this model.

## Run locally

Python 3.10+; a CPU is sufficient. Run all commands from this repository folder.

```bash
python -m venv .venv
# Windows PowerShell
.venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e ".[demo,dev]"
python -m tempra.cli train --epochs 20 --output runs/demo
python -m pytest -q
streamlit run app.py
```

The demo generates 900 independent synthetic windows with 32 steps and two resource channels. Training writes a checkpoint, test metrics, learning curves in JSON, and test predictions to `runs/demo/`. The dashboard uses a separate synthetic seed. It never connects to cloud infrastructure.

For local inference, `examples/window.json` contains a synthetic input:

```bash
python -m tempra.cli predict --checkpoint runs/demo/model.pt --input examples/window.json
```

For prepared real data:

```bash
python -m tempra.cli train --data data/windows.jsonl --epochs 30 --output runs/trace
```

This command accepts prepared windows, not raw Google exports. Follow the [data contract](docs/data.md); raw trace ingestion, label construction and verification remain upstream work.

## Architecture

```mermaid
flowchart LR
    R[CPU + memory: T x 2] --> C[Causal residual TCN: dilation 1, 2, 4]
    E[Aligned event tokens: T] --> G[Embedding + unidirectional GRU]
    C --> F[Concatenate + tanh projection]
    G --> F
    F --> A[Temporal softmax attention]
    A --> P[Weighted pooling + linear logit]
    P --> S[Sigmoid failure score]
    S --> B[Validation-selected binary threshold]
    S --> D[Illustrative policy bands]
    D --> O[Operator review; no execution]
```

Hidden size 24; event embedding size 8. The TCN has a 15-step receptive field; the GRU carries earlier event context. Each example is a complete fixed-length observed window, so padding masks are unnecessary. Attention only pools observed steps. The implementation choices are explicit and do not claim to match an unavailable original TEMPRA specification.

## Evaluation

Windows split chronologically 60/20/20 by cutoff. Collection groups spanning boundaries are discarded. Real-data label horizons are purged at boundaries. Normalization fits only training data. Validation loss selects the checkpoint; validation F1 selects the binary threshold. The test partition is evaluated after those choices.

Reports include accuracy, failure precision/recall/F1, ROC-AUC, average precision, Brier score, failure prevalence, confusion matrix, and a majority-class accuracy reference. A balanced logistic regression uses resource summaries and event frequency, with its own validation-selected threshold. See [measured demo results](docs/demo-results.json) and [model card](docs/model-card.md).

Measured synthetic run (seed 42, 20 epochs, 180 test windows):

| Model | Accuracy | Failure F1 | Average precision | ROC-AUC |
| --- | ---: | ---: | ---: | ---: |
| TEMPRA | 83.89% | 0.7010 | 0.7939 | 0.9095 |
| Logistic regression | 82.78% | 0.6869 | 0.7525 | 0.8997 |

Majority-class accuracy is 72.78%. This single synthetic run cannot establish a significant difference. Logistic regression has the lower Brier score (0.1283 versus 0.1375). Validation also covered 21 passing tests, checkpoint inference, and Streamlit initial rendering plus task selection using AppTest. GitHub-hosted CI has not been run; its workflow is included.

Scores are sigmoid estimates, not demonstrated calibrated production probabilities. Weighted loss can affect calibration. Synthetic results establish that the pipeline runs; they cannot establish real-world model quality or superiority over prior studies. A stronger baseline result is valid evidence, not something to hide.

## Decision support

| Score band | Illustrative recommendation |
| --- | --- |
| < 0.30 | Routine monitoring |
| 0.30–<0.50 | Increase monitoring |
| 0.50–<0.70 | Consider saving task state |
| 0.70–<0.90 | Review workload migration |
| ≥ 0.90 | Investigate node; review isolation |

These default bands are not learned or cost-validated. Task failure does not prove node failure. Checkpoint support, migration feasibility, node-level corroboration, cooldowns, and operator approval would be needed in a real system. No action is executed, and no live or simulated recovery benefit is claimed.

## Repository map

- `src/tempra/model.py`: causal TCN, GRU, fusion and attention.
- `src/tempra/data.py`: synthetic generator, prepared-data validation and split logic.
- `src/tempra/cli.py`: training, baseline, reporting and inference.
- `src/tempra/policy.py`: pure recommendation function.
- `app.py`: synthetic Streamlit demonstration.
- `web/`: public browser demo with exported synthetic weights and tested JavaScript inference.
- `scripts/export_web.py`: PyTorch weight and parity-fixture export.
- `vercel.json`: static deployment configuration; GitHub is connected to Vercel for future deployments.
- `tests/`: causality, gradients, leakage, policy boundaries and end-to-end checks.
- `docs/`: data contract, limitations, results and interview walkthrough.

## Presenting this project

Use the [interview guide](docs/interview-guide.md) to understand design choices and demonstrate the code. Describe only work you understand and have personally reviewed. Development of this initial implementation was assisted by OpenAI Codex; no claim of unaided authorship or paper reproduction is made.

Example portfolio wording after reviewing and running the project:

> Built and evaluated a TEMPRA-inspired PyTorch prototype combining causal temporal convolutions, GRU task-event encoding and temporal attention. Added baseline comparison, leakage checks, inference and a recommendation-only dashboard; validated the pipeline on synthetic data.

## Data references

Google's [2019 trace overview](https://github.com/google/cluster-data/blob/master/ClusterData2019.md) describes eight Borg cells and the trace access terms. The [official v3 schema](https://github.com/google/cluster-data/blob/master/clusterdata_trace_format_v3.proto) defines resource fields and event codes. Follow the source dataset's attribution terms; no Google data or attached PDFs are redistributed here.

Original code is provided under the [MIT license](LICENSE). Third-party dependencies and datasets retain their own terms.
