# Interview guide

**60 seconds:** "I predict, when a GPU job is submitted, whether it will fail, on six real clusters from two organisations. The main lesson is about measurement: the best model depends on how you count the review budget. Count jobs, and a model trained on cost wins. Count GPU-hours, and it loses to a plain classifier. Then I asked whether clusters can learn together without sharing logs. A cluster with plenty of history gains no clear accuracy from federated learning. A federated model does help an organisation it never trained on find failures, on average, but its gain in GPU-hours caught is mostly not clear."

Say "I" only for work you have reviewed and can explain. The numbers:

<!-- headline -->
If an operator can review **10% of jobs**, a model trained on cost catches 68% of failed GPU-hours, but the jobs it flags use 63% of all GPU-hours. A plain failure classifier (LightGBM) catches 11%. If they can review jobs worth **25% of GPU-hours**, the order flips: LightGBM catches 55% and the cost model 23%, about what random picks would. But the user's recent failure rate, with no model at all, catches 51%, and LightGBM is clearly better than it on only 1 of 5 clusters (Venus).
<!-- /headline -->

<!-- answer -->
- **An established cluster gains no clear accuracy from federated learning.** For the small neural network (MLP), mean average precision (AP) is 0.696 with FedAvg and 0.703 when each cluster trains alone. FedAvg does match training on pooled data (0.696). FedProx does not help.
- **A federated model can help a cluster it never trained on.** With the whole target organisation left out, FedAvg beats the user's recent failure rate on mean AP in both directions and with both models. Helios to Acme: +0.023 (+0.002 to +0.078) with logistic regression and +0.052 (+0.026 to +0.133) with the MLP. Acme to Helios, which has only two clients: +0.057 (+0.044 to +0.075) and +0.076 (+0.065 to +0.093). The gain is not clear for Kalos with logistic regression. In failed GPU-hours caught, the mean gain is clear in 1 of 4 cases (logistic regression, Acme to Helios).
- **Transfer, not federated: LightGBM trained on the other organisation's pooled logs** beats the user's rate on AP on 6 of 6 clusters. On 5 of 6, the cluster needs more than 7 days of its own data to match it. With logistic regression, also trained on pooled logs, Saturn and Uranus need only one day. We did not measure days to match for FedAvg.
- **The gain in GPU-hours is small.** At the 25% budget, FedAvg on all six clusters minus training alone is +3 points (+1 to +5) for logistic regression and +2 points (-0 to +4) for the MLP.
- **One cluster can wreck a plain average.** Scaling its update cuts the MLP's mean AP by 0.38. Median or trimmed mean removes almost all of that harm. Krum costs 0.026 AP even when nobody attacks. The defences were tested with one attacker, six similar clusters and three simple attacks, so this does not show general robustness.
<!-- /answer -->

**Why does the winner flip?** The cost model puts the largest jobs first. That is good when you count jobs, but a few of them use up a GPU-hour budget, and many of them succeed.

**Did the budget rule cause the cost model's zero on Seren?** No.

<!-- rule-check -->
The job that crosses the 25% limit is counted in part. Stopping there or skipping it does not rescue the cost model on Seren: 0.2% in part, 0.2% if we stop, 0.3% if we skip.
<!-- /rule-check -->

**Is a failed GPU-hour a wasted one?** Not always. Checkpointed work survives, and the trace does not record it.

**How do you avoid leakage?** A past job enters a history feature only after it ends. Splits are chronological, and jobs still running at a boundary are dropped. Tests check both.

**Does federated learning help?** Not clearly for an established cluster: FedAvg matches pooled data but does not beat the cluster's own model on average precision. The evidence for a new cluster is FedAvg with the whole target organisation left out: on average it beats the user's failure rate for both models and both directions. One direction has only two clients.

**Isn't LightGBM transfer your evidence for federated learning?** No. It was trained on pooled logs. It shows that failure patterns carry over between organisations, not that federated training works.

**Is the cost model bad, then?** Not if you count jobs. It catches the most failed GPU-hours per job reviewed, but it does so by flagging the largest jobs, which use most of the cluster.

**Why does Earth's learning curve fall at 30 days?**

<!-- earth-note -->
**Why Earth falls after 14 days.** Its LightGBM model matches at 14 days (0.949) but drops to 0.806 at 30, with all three seeds (0.945 / 0.949 / 0.953 to 0.820 / 0.805 / 0.793). By our rule a match must hold for every longer window, so Earth counts as more than 30 days. Between day 14 and day 30, one user's burst enters the training data: the busiest user's share goes from 12% to 57% of the jobs, and the failure rate goes from 24% to 8%. Most of the drop shows on the one test day with the most failures: AP falls by 0.13 in day resamples that include it and by 0.04 in those that do not. The training burst is the likely cause, but we did not retrain without it to check. Logistic regression barely moves (0.952 to 0.945).
<!-- /earth-note -->

**Why did label flipping do so little?** The loss was below the threshold set in the plan. One of six equally weighted clients was lying, so the other five outweigh it. Scaling the update by six removes that protection.

**Is the federated setup robust, then?** I can't claim that. I tested one attacker, six similar clusters and three simple attacks. Two attackers, or an attacker who knows the defence, could do much worse.

**Why does Krum cost accuracy with no attacker?** It keeps one cluster's update and throws away the other five. My explanation is that the clusters differ, so one update is not enough; I did not test that.

**Why call phase 3 exploratory?** I had already seen the test sets. The plan was fixed in advance, but only new data could confirm the results.

**What went wrong?** The learning curve first counted days from each cluster's first submitted job. Helios starts with a few long jobs from before regular logging, so its early windows were empty. I moved the clock to the first finished job before looking at any phase 3 score, and report both.

**What is new here?** The measurement on real clusters, not the methods. Fixed-effort ranking comes from software defect prediction. See `docs/related-work.md`.
