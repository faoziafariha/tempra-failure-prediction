# Model card

Purpose: local research and interview demonstration of task failure prediction. Output: sigmoid failure score, attention weights and an illustrative recommendation. Not a cloud controller.

Architecture: causal TCN for CPU/memory; embedding plus unidirectional GRU for aligned event tokens; concatenation, projection, temporal attention and binary head. The prototype uses fixed-length windows with no missing bins.

Training: AdamW, weighted binary cross entropy, gradient clipping, seeded CPU execution, training-only normalization. Lowest validation loss chooses a checkpoint; highest validation F1 on a predefined threshold grid chooses its binary threshold. Logistic regression provides a summary-feature baseline. Numeric results can vary by dependency/platform version.

Evidence: synthetic demonstration and repository tests only. Synthetic labels correlate with noisy resource trends and update frequency by construction. This is not a workload simulator and does not measure cloud reliability. No confidence interval or repeated-seed benchmark is included. No 97.04% reproduction was conducted.

Risks: false alarms, missed failures, distribution shift, class imbalance, uncalibrated scores, collection/machine correlation, and inaccurate upstream labels. Attention weights are associations within the model, not causal root causes. Thresholded task risk cannot establish that a node should be isolated.

Recovery: recommendation function only. No migration, checkpointing or isolation code. No live-cloud or simulated recovery experiment. Recovery success, MTTR, saved compute, costs and availability improvements are unmeasured.

Next research steps: build and audit a raw-trace preparation pipeline; preregister label/horizon/exclusion choices; evaluate multiple seeds and cell holdouts; compare resource-only/event-only/no-attention ablations; calibrate scores on held-out validation data; choose policy thresholds from explicit costs; assess action feasibility and policy outcomes in a separate controlled experiment.

Provenance: implementation based on the user-supplied TEMPRA description, with design details chosen for this prototype. The provided BGP-Net PDF is unrelated. The integrity-guidelines PDF is reference material, not authorization to change manuscripts or submit anything. Original PDFs are not included. This implementation and documentation were created with OpenAI Codex assistance and require the portfolio owner's review.
