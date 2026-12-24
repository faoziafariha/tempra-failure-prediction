# Interview guide

**60 seconds:** "I predict, when a GPU job is submitted, whether it will fail, on six real clusters from two organisations. The main lesson is about measurement: if you review the top 10% of jobs, a good classifier misses the expensive failures, but if every model may flag the same share of GPU-hours, it beats a model trained on cost on four of the six clusters. A simple rule, the user's recent failure rate, does about as well on cost. My next step is federated training: can five clusters help a sixth without sharing logs?"

Say "I" only for work you have reviewed and can explain.

**Why not report accuracy?** 77% of Seren test jobs do not fail, so always predicting "no failure" scores 77%.

**How do you avoid leakage?** A past job enters a history feature only after it ends. Splits are chronological, and jobs still running at a boundary are dropped. Tests check both.

**Does federated learning help?** It nearly matches pooled data. It does not clearly beat local training here, and two clients is a small study.

**Didn't the cost model solve it?** No. It mostly finds large jobs. Given the same GPU-hour budget, it catches clearly fewer failed GPU-hours than the plain classifier on four of six clusters.

**Why is the neural network needed?** For accuracy, it is not: TEMPRA does not reliably beat LightGBM given the same history, so it was dropped. A small network is needed only for federated averaging.

**Is a failed GPU-hour a wasted one?** Not always. Checkpointed work survives, and the trace does not record it.
