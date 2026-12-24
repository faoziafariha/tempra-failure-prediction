# Model card

**Purpose:** research on GPU job failure prediction. Not for controlling a cluster.

**Evaluated:** LightGBM, logistic regression, a small neural network trained locally, pooled and federated, and the TEMPRA sequence model, on six clusters from AcmeTrace (2023) and Helios (2020). Results: `docs/cluster-results.json` and `docs/phase3-results.json` (exploratory).

**Not recommended:** the TEMPRA sequence model, which does not reliably beat LightGBM given the same job history; a model trained on cost when the review budget is counted in GPU-hours; a plain federated average when a participant may be malicious.

**Known risks:** scores follow user history and may treat users unevenly; failure labels mix user errors and infrastructure faults; failed GPU-hours are an upper bound on waste; ranking by failure probability misses costly failures when the review limit is a number of jobs; probabilities have not been checked for calibration; performance shifts over time and between clusters; federated updates were not protected against information leaks.
