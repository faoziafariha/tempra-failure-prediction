# Model card

**Purpose:** research on GPU job failure prediction. Not for controlling a cluster.

**Evaluated:** LightGBM, logistic regression and a small MLP (local, pooled, FedAvg) on AcmeTrace, March-August 2023. Results: `docs/acme-results.json`.

**Not yet evaluated on real data:** the TEMPRA temporal model (`model.py`). It awaits windows from the Alibaba ASI 2026 trace.

**Known risks:** scores follow user history and may treat users unevenly; failure labels mix user errors and infrastructure faults; ranking by failure probability misses costly failures; probabilities have not been checked for calibration; performance shifts over time and between clusters.
