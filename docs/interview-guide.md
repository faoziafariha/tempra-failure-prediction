# Interview guide

**60 seconds:** "I predict, when a GPU job is submitted, whether it will fail, on six real clusters from two organisations. The main lesson is about measurement: the best model depends on how you count the review budget. Count jobs, and a model trained on cost wins. Count GPU-hours, and it loses to a plain classifier. Then I asked whether clusters can learn together without sharing logs. A cluster with plenty of history gains no clear accuracy from federated learning. The benefit is for a new cluster with little history, and even there it catches only a few points more GPU-hours."

Say "I" only for work you have reviewed and can explain. The numbers:

<!-- headline -->
If an operator can review **10% of jobs**, a model trained on cost catches 68% of failed GPU-hours and a plain failure classifier 11%. If they can review jobs worth **25% of GPU-hours**, the order flips: the classifier catches 55% and the cost model 23%, about what random picks would. The user's recent failure rate, with no model at all, catches 51%.
<!-- /headline -->

<!-- answer -->
- **An established cluster gains no clear accuracy from federated learning.** For the small neural network, mean average precision (AP) is 0.696 with FedAvg and 0.703 when each cluster trains alone. FedAvg does match training on pooled data (0.696). FedProx does not help.
- **The benefit is for a new cluster with little history.** LightGBM trained only on the other organisation beats the user's recent failure rate on AP on 6 of 6 clusters. On 5 of 6, the cluster needs more than 7 days of its own data to match it. With logistic regression, Saturn and Uranus need only one day.
- **The gain in GPU-hours is small.** At the 25% budget, the transferred model catches more than the user's rate by +7 points (+2 to +11) on average with logistic regression, and by +4 points (-2 to +10) with LightGBM, which is not a clear gain. FedAvg minus training alone is +3 points (+1 to +5) for logistic regression and +2 points (-0 to +4) for the network.
- **One cluster can wreck a plain average.** Scaling its update cuts the network's mean AP by 0.38. Median or trimmed mean removes almost all of that harm. Krum costs 0.026 AP even when nobody attacks. The defences were tested with one attacker, six similar clusters and three simple attacks, so this does not show general robustness.
<!-- /answer -->

**Why does the winner flip?** The cost model puts the largest jobs first. That is good when you count jobs, but a few of them use up a GPU-hour budget, and many of them succeed.

**Did the budget rule cause the cost model's zero on Seren?** No.

<!-- rule-check -->
The job that crosses the 25% limit is counted in part. Stopping there or skipping it does not rescue the cost model on Seren: 0.2% in part, 0.2% if we stop, 0.3% if we skip.
<!-- /rule-check -->

**Is a failed GPU-hour a wasted one?** Not always. Checkpointed work survives, and the trace does not record it.

**How do you avoid leakage?** A past job enters a history feature only after it ends. Splits are chronological, and jobs still running at a boundary are dropped. Tests check both.

**Does federated learning help?** Not clearly for an established cluster: FedAvg matches pooled data but does not beat the cluster's own model on average precision. The benefit is for a new cluster with little history, and with logistic regression some clusters catch up after one day.

**Why did label flipping do so little?** The loss was below the threshold set in the plan. One of six equally weighted clients was lying, so the other five outweigh it. Scaling the update by six removes that protection.

**Is the federated setup robust, then?** I can't claim that. I tested one attacker, six similar clusters and three simple attacks. Two attackers, or an attacker who knows the defence, could do much worse.

**Why does Krum cost accuracy with no attacker?** It keeps one cluster's update and throws away the other five. My explanation is that the clusters differ, so one update is not enough; I did not test that.

**Why call phase 3 exploratory?** I had already seen the test sets. The plan was fixed in advance, but only new data could confirm the results.

**What went wrong?** The learning curve first counted days from each cluster's first submitted job. Helios starts with a few long jobs from before regular logging, so its early windows were empty. I moved the clock to the first finished job before looking at any phase 3 score, and report both.

**What is new here?** The measurement on real clusters, not the methods. Fixed-effort ranking comes from software defect prediction. See `docs/related-work.md`.
