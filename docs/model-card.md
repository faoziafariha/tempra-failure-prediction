# Model card

**Purpose:** research on GPU job failure prediction. Not for controlling a cluster.

**Evaluated:** LightGBM, logistic regression and the TEMPRA sequence model on six clusters from AcmeTrace (2023) and Helios (2020). Results: `docs/cluster-results.json`. An earlier two-cluster run with a small MLP and FedAvg is in `docs/acme-results.json`.

**Not recommended:** the TEMPRA sequence model. It does not reliably beat LightGBM given the same job history.

**Known risks:** scores follow user history and may treat users unevenly; failure labels mix user errors and infrastructure faults; ranking by failure probability misses costly failures when the review limit is a number of jobs; probabilities have not been checked for calibration; performance shifts over time and between clusters.
