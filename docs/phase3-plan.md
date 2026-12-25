# Phase 3 plan

Written and committed before any phase 3 model was trained. **Phase 3 is exploratory:** the test sets were already viewed in phase 2, so its results can suggest conclusions but not confirm them.

## Shared setup

- Clusters, features, 60/20/20 time split, three seeds (0, 1, 2) and day-level 95% intervals (300 resamples) are the same as in phase 2.
- **Main outcomes:** average precision (AP), and the share of failed GPU-hours caught when flagging 25% of all GPU-hours ("cost at 25%"). Kalos is left out of every cost average.
- For averages over clusters, days are resampled separately inside each cluster and the averages are recomputed.
- Settings are chosen on validation data only. No model, attack or dataset is added after results are seen.

## A. Transfer to a new organisation

- **Directions:** Helios (Earth, Saturn, Uranus, Venus; 2020) to Seren and Kalos, and Acme (Seren, Kalos; 2023) to each Helios cluster. The second uses later data to predict earlier jobs.
- **Models:** LightGBM and logistic regression.
- **Compared with:** the user's recent failure rate (no training) and the cluster's own model (full training split).
- **Learning curve:** the same two models trained on the cluster's first 1, 3, 7, 14 and 30 days, counted from its first job. Only jobs that ended inside the window are used. LightGBM stops early on the last 20% of the window; if that part lacks both classes, it uses 100 trees.
- **"Matches":** the shortest window where the local AP is no more than 0.01 below the transferred model's AP, and stays so for every longer window.
- **Success:** the transferred model beats the user's failure rate (interval of the AP difference above zero) and the local model needs more than 7 days to match it. If 7 days or fewer are enough, the benefit is small.

## B. Federated training

- **Models:** logistic regression (one linear layer, Adam, learning rate 0.01) and a small MLP (64 and 32 units, Adam, learning rate 0.001).
- **Training:** 60 rounds of 50 local steps, batch size 512, every cluster weighted equally. Local training is the same procedure with one client. Pooled training is one client holding all rows, so large clusters count more there.
- **Methods:** local, pooled, FedAvg, FedProx. FedProx strength is picked from 0.001, 0.01 and 0.1 on validation AP with seed 0. LightGBM from phase 2 and part A is the reference.
- **Scaling** uses per-cluster counts, sums and sums of squares; no rows leave a cluster.
- **Checkpoint:** best round by mean validation AP over the training clusters.
- **Settings:** all six clusters as clients, and leave-one-organisation-out. Acme to Helios has only two clients, so it is weak evidence.
- **Success:** FedAvg is "close to pooled" if its AP is within 0.01 on at least five of six clusters. It "helps" a cluster if the interval of FedAvg minus local AP is above zero. FedProx "helps" if it beats FedAvg that way on at least four clusters and is worse on none.

## C. One malicious cluster

- Six clients, one attacker, each cluster attacking in turn. Only the five honest clusters are scored. Both models from part B.
- **Attacks:**
  1. *Label flipping:* the attacker flips all its training labels.
  2. *Scaled update:* it also multiplies its update by 6, the number of clients, which lets it replace a plain average.
  3. *Costly-failure flipping:* it relabels only its costliest 10% of failed jobs, by GPU-hours, as not failed.
- **Aggregation:** plain mean, coordinate-wise median, trimmed mean (drop the highest and lowest value) and Krum with f = 1. Krum needs 2f + 3 = 5 clients, so six is enough for one attacker and not for two.
- The last round is used, because a malicious client could also lie about validation scores. Scaling statistics are assumed honest; attacks on them are not studied.
- **Cost of a defence:** the same aggregation with no attacker, minus the plain mean with no attacker, on the same clusters.
- **Success:** an attack is "harmful" if it lowers mean honest AP by at least 0.02, or cost at 25% by at least 5 points, with an interval that excludes zero. A defence "works" if it wins back at least half of that loss and costs less than 0.01 AP when nobody attacks.

## Change made during the run

Recorded before any phase 3 test score was looked at.

- **Problem:** the learning curve counted days from each cluster's first *submitted* job. The Helios traces begin with a few long jobs submitted before regular logging, so their first 1, 3 and 7 days contain no finished job and the run stopped with an error.
- **Change:** the clock now starts at the first *finished* job, for all six clusters. The original clock is still run and reported as `curve_as_planned`; a window with no finished job has no model and scores as a constant prediction.
- Nothing else in the plan changed.
