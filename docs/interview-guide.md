# Interview guide

**60 seconds:** "Failure predictors are usually scored on how many failures they catch. On real GPU traces from two LLM clusters, I found that a classifier with an AUC of 0.87 catches only about 2% of the GPU-hours spent on failed jobs, because 1% of failures hold 90% of the cost. I also compared local, pooled and federated training. My next step is telling apart the large jobs that fail from the large jobs that succeed, using the 2026 Alibaba trace."

Say "I" only for work you have reviewed and can explain.

**Why not report accuracy?** 77% of Seren test jobs do not fail, so always predicting "no failure" scores 77%.

**How do you avoid leakage?** A past job enters a history feature only after it ends. Splits are chronological, and jobs still running at a boundary are dropped. Tests check both.

**Does federated learning help?** It nearly matches pooled data. It does not clearly beat local training here, and two clients is a small study.

**Didn't the cost model solve it?** No. It flags jobs holding 88% of all GPU-hours, so it mostly finds large jobs.

**Why is the neural network needed?** On this data it is not clearly better than LightGBM or logistic regression. It is needed for federated averaging, and the temporal model needs the hourly data in the ASI trace.

**Is a failed GPU-hour a wasted one?** Not always. Checkpointed work survives, and the trace does not record it.
