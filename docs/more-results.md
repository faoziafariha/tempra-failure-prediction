# More results

Tables behind the [README](../README.md), written by `scripts/readme_tables.py` from the results files.

> **Phase 3 (transfer, federated training, attacks) is exploratory.** The test sets had already been viewed in phase 2, so it can suggest conclusions but not confirm them.

## Judged against the plan

The criteria were set in [phase3-plan.md](phase3-plan.md) before any run.

<!-- verdicts -->
| Question | Result |
| --- | --- |
| Transferred LightGBM (not federated) beats the user's rate on AP | 6 of 6: Seren, Kalos, Earth, Saturn, Uranus and Venus |
| ... and the cluster needs more than 7 days to match it | 5 of 6: Seren, Kalos, Earth, Uranus and Venus |
| Transferred LightGBM (not federated) catches clearly more failed GPU-hours than the user's rate | 0 of 5: none |
| Transferred Logistic regression (not federated) beats the user's rate on AP | 5 of 6: Seren, Earth, Saturn, Uranus and Venus |
| ... and the cluster needs more than 7 days to match it | 3 of 6: Seren, Earth and Venus |
| Transferred Logistic regression (not federated) catches clearly more failed GPU-hours than the user's rate | 1 of 5: Earth |
| FedAvg close to pooled, Logistic regression | yes, 6 of 6 |
| FedAvg clearly better / worse than local on AP, Logistic regression | better: Earth; worse: Kalos |
| FedProx helps, Logistic regression | no, clearly better on 2 of 6 |
| FedAvg close to pooled, MLP | yes, 5 of 6 |
| FedAvg clearly better / worse than local on AP, MLP | better: Earth; worse: Saturn |
| FedProx helps, MLP | no, clearly better on 0 of 6 |
| Label flipping, Logistic regression | not harmful by our threshold |
| Scaled update, Logistic regression | harmful; defences that work: Median, Trimmed mean, Krum |
| Costly-failure flipping, Logistic regression | not harmful by our threshold |
| Label flipping, MLP | not harmful by our threshold |
| Scaled update, MLP | harmful; defences that work: Median, Trimmed mean |
| Costly-failure flipping, MLP | not harmful by our threshold |
<!-- /verdicts -->

## Average precision by training data (LightGBM, mean of three seeds)

The four Helios clusters share many users, so "other five" is weaker evidence than six independent sites would give. The cross-organisation test in the README avoids this.

<!-- training -->
| Cluster | User's rate | Own data | All six | Other five | Other five minus own (95% interval) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Seren | 0.673 | 0.732 | 0.734 | 0.726 | -0.006 (-0.018 to +0.012) |
| Kalos* | 0.794 | 0.850 | 0.878 | 0.876 | +0.026 (-0.021 to +0.119) |
| Earth | 0.948 | 0.962 | 0.963 | 0.962 | +0.001 (-0.001 to +0.014) |
| Saturn | 0.406 | 0.520 | 0.513 | 0.510 | -0.010 (-0.023 to -0.001) |
| Uranus | 0.365 | 0.476 | 0.487 | 0.482 | +0.006 (-0.026 to +0.035) |
| Venus | 0.519 | 0.628 | 0.636 | 0.635 | +0.008 (-0.014 to +0.028) |
<!-- /training -->

## Average precision within job-size groups (LightGBM, own data; failure rate in brackets)

<!-- size -->
| Cluster | 1 GPU | 2-7 GPUs | 8+ GPUs | 8+ GPUs: share of failed GPU-hours |
| --- | ---: | ---: | ---: | ---: |
| Seren | 0.744 (0.200) | 0.787 (0.339) | 0.592 (0.275) | 96% |
| Kalos* | 0.844 (0.360) | no jobs | 0.896 (0.315) | 100% |
| Earth | 0.982 (0.203) | 0.491 (0.276) | 0.582 (0.239) | 51% |
| Saturn | 0.538 (0.090) | 0.491 (0.211) | 0.492 (0.106) | 73% |
| Uranus | 0.423 (0.132) | 0.622 (0.278) | 0.476 (0.152) | 91% |
| Venus | 0.605 (0.199) | 0.587 (0.205) | 0.698 (0.189) | 71% |
<!-- /size -->

## The sequence model minus LightGBM with the same history (average precision, 95% interval)

<!-- sequence -->
| Cluster | Own data | All six | Other five |
| --- | ---: | ---: | ---: |
| Seren | -0.004 (-0.018 to +0.019) | +0.003 (-0.015 to +0.011) | +0.018 (-0.000 to +0.029) |
| Kalos* | -0.009 (-0.061 to +0.003) | -0.008 (-0.014 to -0.002) | -0.016 (-0.027 to -0.011) |
| Earth | +0.000 (-0.012 to +0.003) | -0.001 (-0.013 to -0.000) | -0.001 (-0.018 to -0.000) |
| Saturn | -0.004 (-0.010 to +0.003) | -0.014 (-0.020 to -0.006) | -0.011 (-0.025 to +0.002) |
| Uranus | +0.017 (+0.005 to +0.026) | -0.004 (-0.013 to +0.002) | +0.019 (+0.007 to +0.028) |
| Venus | -0.022 (-0.052 to -0.000) | -0.012 (-0.020 to -0.006) | -0.010 (-0.020 to -0.003) |
<!-- /sequence -->

The sequence model reads each user's last 20 finished jobs as a sequence. Wins and losses are small and depend on the cluster, so it was dropped. The code stays so the comparison can be repeated.

## Earth's very high score

<!-- earth -->
LightGBM's ROC-AUC of 0.986 on Earth comes mostly from one burst. One user submitted 73% of the test jobs, and one day holds 62% of the test failures (99% of them from that user). Without that user and that day and the day before, it is 0.832. The user's recent failure rate alone scores 0.981 on the full test set.
<!-- /earth -->

## Budget rule: what happens to the job that crosses the limit

Share of failed GPU-hours caught at the 25% budget when that job counts in part, when flagging stops there, or when it is skipped and flagging goes on.

<!-- rules -->
| Cluster | LightGBM: part / stop / skip | Cost model: part / stop / skip |
| --- | ---: | ---: |
| Seren | 64.0% / 64.0% / 64.1% | 0.2% / 0.2% / 0.3% |
| Kalos* | 46.0% / 41.8% / 49.2% | 39.1% / 36.4% / 36.7% |
| Earth | 51.7% / 51.7% / 51.7% | 31.1% / 30.9% / 31.7% |
| Saturn | 42.1% / 42.1% / 42.1% | 19.3% / 19.3% / 19.3% |
| Uranus | 50.7% / 50.7% / 50.7% | 42.5% / 42.5% / 42.5% |
| Venus | 65.2% / 65.2% / 65.3% | 23.3% / 23.3% / 23.4% |
<!-- /rules -->

## Transfer with logistic regression (pooled logs, not federated)

<!-- transfer-logistic -->
| Test cluster | Transferred AP | Own AP | AP minus user's rate | Cost at 25% minus user's rate, points |
| --- | ---: | ---: | ---: | ---: |
| Seren | 0.717 | 0.733 | +0.044 (+0.023 to +0.062) | +6 (-6 to +17) |
| Kalos* | 0.794 | 0.845 | -0.000 (-0.039 to +0.106) | -9 (-80 to +85) |
| Earth (later data) | 0.961 | 0.956 | +0.014 (+0.004 to +0.081) | +19 (+4 to +34) |
| Saturn (later data) | 0.467 | 0.477 | +0.061 (+0.044 to +0.076) | -2 (-7 to +3) |
| Uranus (later data) | 0.427 | 0.430 | +0.062 (+0.047 to +0.073) | +2 (-3 to +6) |
| Venus (later data) | 0.585 | 0.515 | +0.066 (+0.019 to +0.097) | +8 (-0 to +17) |
<!-- /transfer-logistic -->

## Learning curve in failed GPU-hours caught at the 25% budget (LightGBM)

<!-- days-cost -->
| Test cluster | User's rate | Transferred | 1 day | 3 days | 7 days | 14 days | 30 days |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Seren | 67% | 71% | 21% | 68% | 70% | 65% | 76% |
| Kalos* | 46% | 38% | 1% | 1% | 55% | 35% | 37% |
| Earth (later data) | 40% | 49% | 47% | 27% | 35% | 46% | 49% |
| Saturn (later data) | 41% | 39% | 32% | 39% | 43% | 40% | 43% |
| Uranus (later data) | 53% | 57% | 44% | 47% | 43% | 49% | 56% |
| Venus (later data) | 56% | 60% | 61% | 61% | 62% | 62% | 64% |
<!-- /days-cost -->

## Days to match, with the clock as first planned

The plan counted days from the first submitted job. Helios begins with a few long jobs from before regular logging, so early windows hold no finished jobs.

<!-- days-planned -->
| Test cluster | LightGBM | Logistic regression | Finished jobs in the first 1 / 3 / 7 / 14 / 30 days |
| --- | ---: | ---: | ---: |
| Seren | more than 30 | more than 30 | 94 / 246 / 430 / 1,352 / 3,881 |
| Kalos* | more than 30 | 30 | 40 / 47 / 69 / 148 / 2,213 |
| Earth (later data) | more than 30 | more than 30 | 0 / 0 / 0 / 679 / 5,441 |
| Saturn (later data) | 30 | 14 | 0 / 0 / 0 / 968 / 102,327 |
| Uranus (later data) | 30 | 14 | 0 / 0 / 0 / 8,726 / 42,599 |
| Venus (later data) | more than 30 | more than 30 | 0 / 0 / 0 / 54 / 10,625 |
<!-- /days-planned -->

## FedAvg against local and pooled training (averages)

<!-- federated-diff -->
| Training clusters | Model | FedAvg minus local, AP | FedAvg minus pooled, AP | FedAvg minus local, cost points | FedProx minus FedAvg, AP |
| --- | ---: | ---: | ---: | ---: | ---: |
| All six clusters | Logistic regression | -0.003 (-0.014 to +0.007) | +0.000 (-0.001 to +0.004) | +3 (+1 to +5) | +0.000 (-0.000 to +0.000) |
| All six clusters | MLP | -0.007 (-0.011 to +0.003) | +0.000 (-0.001 to +0.002) | +2 (-0 to +4) | +0.000 (-0.000 to +0.001) |
| Helios to Acme | Logistic regression | -0.034 (-0.059 to -0.013) | -0.000 (-0.005 to +0.005) | +8 (+3 to +13) | +0.000 (-0.000 to +0.000) |
| Helios to Acme | MLP | -0.033 (-0.043 to -0.001) | -0.001 (-0.005 to +0.003) | +3 (-1 to +9) | +0.003 (+0.001 to +0.005) |
| Acme to Helios (2 clients, later data) | Logistic regression | +0.017 (-0.000 to +0.028) | +0.007 (+0.004 to +0.012) | +0 (-2 to +4) | -0.000 (-0.000 to -0.000) |
| Acme to Helios (2 clients, later data) | MLP | -0.010 (-0.020 to +0.001) | -0.001 (-0.004 to +0.002) | -0 (-3 to +4) | -0.000 (-0.001 to +0.001) |
<!-- /federated-diff -->

## FedAvg against the user's rate on an organisation it never saw, per cluster

Acme to Helios has only two clients.

<!-- loo-clusters -->
| Training to test | Model | Test cluster | FedAvg minus user's rate, AP | Failed GPU-hours caught at the 25% budget, FedAvg minus user's rate, points |
| --- | ---: | ---: | ---: | ---: |
| Helios to Acme | Logistic regression | Seren | +0.043 (+0.021 to +0.061) | +8 (-4 to +19) |
| Helios to Acme | Logistic regression | Kalos* | +0.003 (-0.033 to +0.119) | -9 (-80 to +85) |
| Helios to Acme | MLP | Seren | +0.062 (+0.037 to +0.079) | +9 (-0 to +21) |
| Helios to Acme | MLP | Kalos* | +0.041 (+0.000 to +0.206) | +2 (-67 to +85) |
| Acme to Helios | Logistic regression | Earth | +0.010 (+0.003 to +0.065) | +18 (+4 to +34) |
| Acme to Helios | Logistic regression | Saturn | +0.067 (+0.051 to +0.084) | -4 (-11 to +2) |
| Acme to Helios | Logistic regression | Uranus | +0.077 (+0.053 to +0.093) | -0 (-10 to +7) |
| Acme to Helios | Logistic regression | Venus | +0.072 (+0.034 to +0.105) | +8 (+1 to +17) |
| Acme to Helios | MLP | Earth | +0.011 (+0.003 to +0.060) | +8 (-14 to +28) |
| Acme to Helios | MLP | Saturn | +0.089 (+0.072 to +0.104) | +2 (-8 to +13) |
| Acme to Helios | MLP | Uranus | +0.105 (+0.085 to +0.121) | -3 (-12 to +7) |
| Acme to Helios | MLP | Venus | +0.098 (+0.065 to +0.124) | +6 (-5 to +16) |
<!-- /loo-clusters -->

## Federated training on all six clusters, per cluster

<!-- federated-clusters -->
| Cluster | Model | Local | Pooled | FedAvg | FedAvg minus local, AP | FedAvg minus pooled, AP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Seren | Logistic regression | 0.733 | 0.724 | 0.720 | -0.014 (-0.033 to +0.012) | -0.005 (-0.014 to +0.005) |
| Kalos* | Logistic regression | 0.848 | 0.803 | 0.795 | -0.052 (-0.082 to -0.014) | -0.007 (-0.012 to +0.009) |
| Earth | Logistic regression | 0.959 | 0.961 | 0.961 | +0.002 (+0.000 to +0.011) | +0.000 (-0.000 to +0.002) |
| Saturn | Logistic regression | 0.473 | 0.467 | 0.471 | -0.001 (-0.006 to +0.002) | +0.004 (+0.002 to +0.006) |
| Uranus | Logistic regression | 0.433 | 0.431 | 0.439 | +0.006 (-0.002 to +0.012) | +0.008 (+0.006 to +0.010) |
| Venus | Logistic regression | 0.532 | 0.575 | 0.576 | +0.044 (-0.002 to +0.078) | +0.001 (-0.004 to +0.011) |
| Seren | MLP | 0.740 | 0.747 | 0.742 | +0.002 (-0.006 to +0.009) | -0.005 (-0.008 to +0.001) |
| Kalos* | MLP | 0.896 | 0.852 | 0.864 | -0.032 (-0.041 to +0.011) | +0.011 (+0.008 to +0.017) |
| Earth | MLP | 0.961 | 0.963 | 0.963 | +0.001 (+0.000 to +0.013) | -0.000 (-0.003 to +0.000) |
| Saturn | MLP | 0.513 | 0.503 | 0.502 | -0.011 (-0.021 to -0.001) | -0.001 (-0.004 to +0.002) |
| Uranus | MLP | 0.482 | 0.483 | 0.479 | -0.003 (-0.015 to +0.006) | -0.004 (-0.008 to -0.002) |
| Venus | MLP | 0.625 | 0.626 | 0.625 | +0.001 (-0.022 to +0.029) | -0.001 (-0.004 to +0.002) |
<!-- /federated-clusters -->

## One malicious cluster: change in failed GPU-hours caught (points, without Kalos)

<!-- attacks-cost -->
| Model | Aggregation | Nobody attacks | Label flipping | Scaled update | Costly-failure flipping |
| --- | ---: | ---: | ---: | ---: | ---: |
| Logistic regression | Plain mean (no defence) | 0 (reference) | -2 (-3 to -0) | -39 (-48 to -31) | +1 (-0 to +2) |
| Logistic regression | Median | -0 (-1 to +0) | -2 (-4 to -0) | -2 (-4 to -0) | +0 (-1 to +1) |
| Logistic regression | Trimmed mean | +0 (-0 to +1) | -2 (-3 to -0) | -2 (-3 to -0) | +0 (-1 to +1) |
| Logistic regression | Krum | -1 (-5 to +2) | -1 (-4 to +2) | -1 (-4 to +2) | -1 (-5 to +2) |
| MLP | Plain mean (no defence) | 0 (reference) | -1 (-2 to +0) | -30 (-36 to -23) | +1 (-0 to +1) |
| MLP | Median | -0 (-2 to +1) | -1 (-2 to +0) | -1 (-2 to +1) | -0 (-2 to +1) |
| MLP | Trimmed mean | -0 (-2 to +1) | -1 (-2 to +1) | -1 (-2 to +1) | -0 (-2 to +1) |
| MLP | Krum | -1 (-4 to +2) | -2 (-4 to +0) | -2 (-4 to +0) | -1 (-4 to +1) |
<!-- /attacks-cost -->

