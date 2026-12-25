# FailBudget

**The review budget changes which model looks best.** Six real GPU clusters, 2 million jobs, and one question: can clusters jointly predict the failures that cost the most GPU-hours, without sharing their logs?

<!-- headline -->
If an operator can review **10% of jobs**, a model trained on cost catches 68% of failed GPU-hours, but the jobs it flags use 63% of all GPU-hours. A plain failure classifier (LightGBM) catches 11%. If they can review jobs worth **25% of GPU-hours**, the order flips: LightGBM catches 55% and the cost model 23%, about what random picks would. But the user's recent failure rate, with no model at all, catches 51%, and LightGBM is clearly better than it on only 1 of 5 clusters (Venus).
<!-- /headline -->

![Share of failed GPU-hours caught against the review budget, counted in jobs and in GPU-hours](docs/budget-figure.svg)

<!-- headline-note -->
Averages over five clusters; Kalos is left out because ten jobs hold 98% of its failed GPU-hours. At the 25% budget the classifier's lead over the cost model is clear on Seren, Earth, Saturn and Venus, and not on Uranus.
<!-- /headline-note -->

"Failed GPU-hours" means GPU time used by jobs that ended in failure. It is an upper bound on waste, because the traces do not record checkpoints.

## Can clusters do this together?

Only partly. An established cluster gains no clear accuracy. A cluster with no training data of its own can start from a federated model that, on average, finds more failures than a simple rule. That model still needs each user's recent job history, and its gain in failed GPU-hours caught is mostly not clear.

<!-- answer -->
- **An established cluster gains no clear accuracy from federated learning.** For the small neural network (MLP), mean average precision (AP) is 0.696 with FedAvg and 0.703 when each cluster trains alone. FedAvg does match training on pooled data (0.696). FedProx does not help.
- **A federated model can help a cluster it never trained on.** With the whole target organisation left out, FedAvg beats the user's recent failure rate on mean AP in both directions and with both models. Helios to Acme: +0.023 (+0.002 to +0.078) with logistic regression and +0.052 (+0.026 to +0.133) with the MLP. Acme to Helios, which has only two clients: +0.057 (+0.044 to +0.075) and +0.076 (+0.065 to +0.093). The gain is not clear for Kalos with logistic regression. In failed GPU-hours caught, the mean gain is clear in 1 of 4 cases (logistic regression, Acme to Helios).
- **Transfer, not federated: LightGBM trained on the other organisation's pooled logs** beats the user's rate on AP on 6 of 6 clusters. On 5 of 6, the cluster needs more than 7 days of its own data to match it. With logistic regression, also trained on pooled logs, Saturn and Uranus need only one day. We did not measure days to match for FedAvg.
- **The gain in GPU-hours is small.** At the 25% budget, FedAvg on all six clusters minus training alone is +3 points (+1 to +5) for logistic regression and +2 points (-0 to +4) for the MLP.
- **One cluster can wreck a plain average.** Scaling its update cuts the MLP's mean AP by 0.38. Median or trimmed mean removes almost all of that harm. Krum costs 0.026 AP even when nobody attacks. The defences were tested with one attacker, six similar clusters and three simple attacks, so this does not show general robustness.
<!-- /answer -->

> **Phase 3 (transfer, federated training, attacks) is exploratory.** The test sets had already been viewed in phase 2, so it can suggest conclusions but not confirm them. The plan and success criteria were committed before any run, with one later change recorded there: [docs/phase3-plan.md](docs/phase3-plan.md).

## Results

### Failed GPU-hours caught when flagging 25% of all GPU-hours

Random flagging catches about 25%. Models are trained on the cluster's own data. Brackets: 95% intervals from resampling whole days.

<!-- cost -->
| Cluster | User's recent failure rate | LightGBM | Cost model | LightGBM x GPUs | Jobs LightGBM flags |
| --- | ---: | ---: | ---: | ---: | ---: |
| Seren | 67% (58%-76%) | 64% (53%-74%) | 0% (0%-0%) | 0% (0%-1%) | 27% |
| Kalos* | 46% (0%-86%) | 46% (4%-85%) | 39% (2%-85%) | 50% (1%-88%) | 52% |
| Earth | 40% (25%-58%) | 52% (42%-61%) | 31% (17%-42%) | 11% (6%-19%) | 23% |
| Saturn | 41% (30%-52%) | 42% (32%-54%) | 19% (10%-32%) | 25% (12%-37%) | 16% |
| Uranus | 53% (39%-68%) | 51% (40%-62%) | 43% (29%-54%) | 44% (30%-56%) | 24% |
| Venus | 56% (38%-81%) | 65% (47%-88%) | 23% (7%-43%) | 38% (18%-60%) | 39% |
<!-- /cost -->

\* Kalos: ten jobs hold almost all failed GPU-hours, so draw no cost conclusions from it.

<!-- rule-check -->
The job that crosses the 25% limit is counted in part. Stopping there or skipping it does not rescue the cost model on Seren: 0.2% in part, 0.2% if we stop, 0.3% if we skip.
<!-- /rule-check -->

This equal-budget measure was added after the first test scores for Venus, Kalos and Uranus had been seen. It is applied to every model alike, and no model or setting was changed because of it.

### The same models when flagging the top 10% of jobs

Share of failed GPU-hours caught / share of all GPU-hours flagged.

<!-- top10 -->
| Cluster | LightGBM: caught / flagged | Cost model: caught / flagged | LightGBM x GPUs: caught / flagged |
| --- | ---: | ---: | ---: |
| Seren | 2% / <1% | 89% / 88% | 82% / 88% |
| Kalos* | <1% / <1% | 41% / 45% | 100% / 99% |
| Earth | <1% / <1% | 85% / 75% | 57% / 71% |
| Saturn | 17% / 10% | 64% / 66% | 63% / 69% |
| Uranus | 13% / 6% | 66% / 54% | 69% / 49% |
| Venus | 23% / 2% | 35% / 33% | 58% / 35% |
<!-- /top10 -->

The cost model catches more here mainly because it flags the largest jobs, which use up most of the GPU-hours.

### Transfer to a new organisation (not federated)

LightGBM trained on the pooled logs of Helios and tested on Acme, or the reverse. This shows that patterns carry over, not that federated learning works; for that, see the next section. "Later data" marks tests where 2023 jobs predict 2020 jobs. Average precision, with 95% intervals:

<!-- transfer -->
| Test cluster | User's rate | Transferred | Own model | Transferred minus user's rate | Transferred minus own |
| --- | ---: | ---: | ---: | ---: | ---: |
| Seren | 0.673 | 0.722 | 0.732 | +0.049 (+0.032 to +0.064) | -0.010 (-0.021 to +0.007) |
| Kalos* | 0.794 | 0.864 | 0.850 | +0.070 (+0.032 to +0.226) | +0.014 (-0.039 to +0.129) |
| Earth (later data) | 0.948 | 0.956 | 0.962 | +0.008 (+0.002 to +0.058) | -0.006 (-0.033 to -0.001) |
| Saturn (later data) | 0.406 | 0.491 | 0.520 | +0.085 (+0.067 to +0.097) | -0.029 (-0.042 to -0.016) |
| Uranus (later data) | 0.365 | 0.469 | 0.476 | +0.104 (+0.082 to +0.120) | -0.007 (-0.037 to +0.018) |
| Venus (later data) | 0.519 | 0.617 | 0.628 | +0.098 (+0.075 to +0.118) | -0.011 (-0.035 to +0.013) |
<!-- /transfer -->

Failed GPU-hours caught at the 25% budget. No single cluster shows a clear gain with LightGBM:

<!-- transfer-cost -->
| Test cluster | User's rate | Transferred | Own model | Transferred minus user's rate, points |
| --- | ---: | ---: | ---: | ---: |
| Seren | 67% | 71% | 64% | +4 (-7 to +16) |
| Kalos* | 46% | 38% | 46% | -8 (-80 to +85) |
| Earth (later data) | 40% | 49% | 52% | +9 (-12 to +28) |
| Saturn (later data) | 41% | 39% | 42% | -2 (-10 to +8) |
| Uranus (later data) | 53% | 57% | 51% | +4 (-7 to +15) |
| Venus (later data) | 56% | 60% | 65% | +4 (-4 to +13) |
<!-- /transfer-cost -->

Averaged over clusters (Kalos left out of the cost columns). This average was added to the report after the per-cluster results were seen:

<!-- transfer-mean -->
| Model | AP minus user's rate | AP minus own model | Cost at 25% minus user's rate, points | Cost at 25% minus own model, points |
| --- | ---: | ---: | ---: | ---: |
| LightGBM | +0.069 (+0.059 to +0.094) | -0.008 (-0.021 to +0.012) | +4 (-2 to +10) | +0 (-2 to +4) |
| Logistic regression | +0.041 (+0.030 to +0.063) | -0.001 (-0.018 to +0.011) | +7 (+2 to +11) | +3 (+0 to +6) |
<!-- /transfer-mean -->

How many days of its own data does a new cluster need to match the transferred model on average precision (within 0.01, and for every longer window)? The answer depends on the model: with logistic regression, some clusters need only one day (last column).

<!-- days -->
| Test cluster | Transferred | 1 day | 3 days | 7 days | 14 days | 30 days | Days to match | Days to match, logistic |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Seren | 0.722 | 0.208 | 0.357 | 0.362 | 0.447 | 0.545 | more than 30 | more than 30 |
| Kalos* | 0.864 | 0.349 | 0.349 | 0.522 | 0.760 | 0.829 | more than 30 | 30 |
| Earth (later data) | 0.956 | 0.846 | 0.861 | 0.900 | 0.949 | 0.806 | more than 30 | more than 30 |
| Saturn (later data) | 0.491 | 0.456 | 0.452 | 0.484 | 0.498 | 0.501 | 7 | 1 |
| Uranus (later data) | 0.469 | 0.373 | 0.387 | 0.409 | 0.470 | 0.467 | 14 | 1 |
| Venus (later data) | 0.617 | 0.473 | 0.531 | 0.530 | 0.579 | 0.581 | more than 30 | more than 30 |
<!-- /days -->

<!-- earth-note -->
**Why Earth falls after 14 days.** Its LightGBM model matches at 14 days (0.949) but drops to 0.806 at 30, with all three seeds (0.945 / 0.949 / 0.953 to 0.820 / 0.805 / 0.793). By our rule a match must hold for every longer window, so Earth counts as more than 30 days. Between day 14 and day 30, one user's burst enters the training data: the busiest user's share goes from 12% to 57% of the jobs, and the failure rate goes from 24% to 8%. Most of the drop shows on the one test day with the most failures: AP falls by 0.13 in day resamples that include it and by 0.04 in those that do not. The training burst is the likely cause, but we did not retrain without it to check. Logistic regression barely moves (0.952 to 0.945).
<!-- /earth-note -->

The same curve in GPU-hours caught is flatter and noisier: on some clusters a few days are enough. See [docs/more-results.md](docs/more-results.md).

### Federated training

Mean average precision / failed GPU-hours caught at the 25% budget. LightGBM cannot be averaged, so it is a reference trained on pooled data, not a federated result.

<!-- federated -->
| Training clusters | Model | Local | Pooled | FedAvg | FedProx | LightGBM (pooled, not federated) | User's rate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| All six clusters | Logistic regression | 0.663 / 56% | 0.660 / 58% | 0.660 / 58% | 0.660 / 58% | 0.702 / 54% | 0.617 / 51% |
| All six clusters | MLP | 0.703 / 55% | 0.696 / 56% | 0.696 / 57% | 0.696 / 57% | 0.702 / 54% | 0.617 / 51% |
| Helios to Acme | Logistic regression | 0.790 / 67% | 0.757 / 73% | 0.756 / 75% | 0.756 / 74% | 0.793 / 71% | 0.734 / 67% |
| Helios to Acme | MLP | 0.818 / 73% | 0.786 / 74% | 0.785 / 76% | 0.788 / 78% | 0.793 / 71% | 0.734 / 67% |
| Acme to Helios (2 clients, later data) | Logistic regression | 0.599 / 53% | 0.609 / 52% | 0.616 / 53% | 0.616 / 53% | 0.633 / 51% | 0.559 / 47% |
| Acme to Helios (2 clients, later data) | MLP | 0.645 / 51% | 0.636 / 51% | 0.635 / 51% | 0.635 / 51% | 0.633 / 51% | 0.559 / 47% |
<!-- /federated -->

Does a federated model help an organisation it never saw? FedAvg against the user's recent failure rate, averaged over the test clusters. Acme to Helios has only two clients, so treat it as weak evidence. For Helios to Acme, the GPU-hours column is Seren alone, because Kalos is left out.

<!-- loo -->
| Training to test | Model | FedAvg minus user's rate, AP | Failed GPU-hours caught at the 25% budget, FedAvg minus user's rate, points |
| --- | ---: | ---: | ---: |
| Helios to Acme | Logistic regression | +0.023 (+0.002 to +0.078) | +8 (-4 to +19) |
| Helios to Acme | MLP | +0.052 (+0.026 to +0.133) | +9 (-0 to +21) |
| Acme to Helios (2 clients, later data) | Logistic regression | +0.057 (+0.044 to +0.075) | +6 (+1 to +10) |
| Acme to Helios (2 clients, later data) | MLP | +0.076 (+0.065 to +0.093) | +3 (-4 to +11) |
<!-- /loo -->

FedAvg against local and pooled training, and per-cluster results, are in [docs/more-results.md](docs/more-results.md).

### One malicious cluster

Change in average precision on the five honest clusters, against a plain average with no attacker. Each cluster takes a turn as the attacker. The defences were tested with one attacker, six similar clusters and three simple attacks. This does not show general robustness.

<!-- attacks -->
| Model | Aggregation | Nobody attacks | Label flipping | Scaled update | Costly-failure flipping |
| --- | ---: | ---: | ---: | ---: | ---: |
| Logistic regression | Plain mean (no defence) | 0 (reference) | -0.005 (-0.011 to -0.003) | -0.490 (-0.514 to -0.428) | -0.001 (-0.003 to +0.000) |
| Logistic regression | Median | -0.003 (-0.005 to -0.001) | -0.005 (-0.009 to -0.001) | -0.005 (-0.009 to -0.001) | -0.003 (-0.005 to -0.001) |
| Logistic regression | Trimmed mean | -0.002 (-0.005 to -0.000) | -0.001 (-0.003 to +0.000) | -0.001 (-0.003 to +0.000) | -0.002 (-0.005 to -0.000) |
| Logistic regression | Krum | -0.009 (-0.018 to -0.002) | -0.006 (-0.014 to -0.002) | -0.006 (-0.014 to -0.002) | -0.008 (-0.017 to -0.003) |
| MLP | Plain mean (no defence) | 0 (reference) | -0.014 (-0.023 to -0.010) | -0.378 (-0.402 to -0.339) | -0.001 (-0.003 to -0.001) |
| MLP | Median | +0.002 (+0.000 to +0.004) | +0.000 (-0.004 to +0.002) | +0.001 (-0.003 to +0.003) | +0.001 (-0.000 to +0.003) |
| MLP | Trimmed mean | +0.000 (-0.001 to +0.001) | -0.002 (-0.007 to -0.000) | -0.003 (-0.007 to -0.001) | -0.000 (-0.001 to +0.001) |
| MLP | Krum | -0.026 (-0.033 to -0.017) | -0.018 (-0.024 to -0.012) | -0.018 (-0.024 to -0.012) | -0.022 (-0.027 to -0.015) |
<!-- /attacks -->

**Judged against the plan:** each success criterion and its result is in [docs/more-results.md](docs/more-results.md#judged-against-the-plan), with the other tables (average precision by training data and job size, the dropped sequence model, Earth's burst, per-cluster federated results, attack costs). Every value: [docs/cluster-results.json](docs/cluster-results.json) and [docs/phase3-results.json](docs/phase3-results.json).

## Related work

Ranking under a fixed review effort is an established idea in software defect prediction, and all federated methods here are existing ones. In a limited search we found no paper that trains a federated model for GPU job failure across real clusters. The closest papers and the exact differences are in [docs/related-work.md](docs/related-work.md).

## Data

<!-- data -->
| Cluster | GPU jobs | Users | First job | Last job | Test jobs (days) | Test failure rate | Failed share of test GPU-hours | Ten costliest failures |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Seren | 450,590 | 118 | 2023-03-01 | 2023-08-16 | 90,118 (28) | 23% | 9% | 31% |
| Kalos* | 19,904 | 12 | 2023-05-17 | 2023-08-16 | 3,981 (40) | 35% | 9% | 98% |
| Earth | 427,148 | 200 | 2020-03-20 | 2020-09-27 | 85,430 (26) | 21% | 7% | 29% |
| Saturn | 698,896 | 333 | 2020-03-18 | 2020-09-27 | 139,781 (36) | 11% | 7% | 40% |
| Uranus | 329,063 | 308 | 2020-03-22 | 2020-09-27 | 65,822 (44) | 15% | 9% | 27% |
| Venus | 125,303 | 276 | 2020-03-18 | 2020-09-27 | 25,061 (27) | 20% | 5% | 54% |
<!-- /data -->

- [AcmeTrace](https://github.com/InternLM/AcmeTrace) (Shanghai AI Lab, NSDI'24, CC BY 4.0): Seren and Kalos, 2023.
- [Helios](https://github.com/S-Lab-System-Group/HeliosData) (SenseTime, SC'21, CC BY 4.0): Earth, Saturn, Uranus and Venus, 2020.

No trace data is redistributed here. Generated values appear only in unit tests and in `examples/window.json`, a sample input for the earlier window pipeline. The page in `web/` shows averages from the results files, never trace rows.

### Data we rejected and why

<!-- rejected -->
**Alibaba ASI GPU trace v2026.** The schema lists `Failed` and `Succeeded` pod states, but we found neither in the hours we read. All 2,259,971 GPU-pod rows of day 0 are `Unknown`. One sampled hour from each of the 185 days (273,421,572 rows) never contains `Failed`, judging by the minimum and maximum state stored in each file; 76 of those days also have `Standby`, which is a capacity status, not an outcome. 78% of day-0 pods disappear with no recorded reason, and guessing that they failed would invent labels.
<!-- /rejected -->

The loader was removed. The audit and check are in [docs/asi-day0-audit.json](docs/asi-day0-audit.json) and [docs/asi-state-check.json](docs/asi-state-check.json); the code that produced them is in commits `199528f` and `d7baa9f`.

## Method

- **Task:** at submission, predict whether a GPU job ends as FAILED, NODE_FAIL or TIMEOUT. Cancelled jobs count as not failed. RUNNING and SUSPENDED jobs are dropped.
- **Features:** requested GPUs, nodes and CPUs, time of day, and the user's history. Only fields that all six clusters have are used, so job type is left out. A past job counts only after it has ended.
- **Split:** 60/20/20 by submission time within each cluster. Jobs whose outcome was unknown at a boundary are removed from the earlier part.
- **Cost model:** LightGBM trained on failed GPU-hours instead of failure.
- **Federated:** logistic regression and a small neural network; 60 rounds of 50 local steps; every cluster weighted equally.
- **Intervals:** three seeds; 95% intervals resample whole days.

## Limits

- The six clusters come from only two organisations.
- Phase 3 is exploratory: its test sets had been viewed in phase 2.
- With two Acme clusters, training on Acme alone has only two clients. Treat Acme to Helios as weak evidence.
- The learning curve trains once on early data and is tested months later. A model retrained every week might do better; we did not test that.
- Attack results cover one attacker, six similar and equally weighted clusters and three simple attacks, and assume honest scaling statistics. They do not show general robustness. Krum needs at least 2f + 3 clients, so two attackers were not tested with it.
- Nothing here gives formal privacy: model updates can leak information, and no secure aggregation or differential privacy was used.
- The Helios clusters share many user IDs (counts in the results file), so "the other five" is not a fully unseen population for them.
- The data is from 2020 and 2023. Testing on Helios with Acme in the training set uses later data to predict earlier jobs.
- Helios timestamps have no time zone. They are read as China time, which affects only the time-of-day features and day boundaries.
- Even a model trained elsewhere uses the target cluster's own job history as input. A new user has none.
- A FAILED state includes user bugs as well as infrastructure faults.
- Many comparisons are reported without a multiple-testing correction. Treat single small wins with care.
- No recovery action is executed or evaluated.

## Reproduce

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\Activate.ps1
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[dev]"
pytest -q

git clone --depth 1 https://github.com/InternLM/AcmeTrace.git data/AcmeTrace
git clone --depth 1 https://github.com/S-Lab-System-Group/HeliosData.git data/HeliosData
unzip data/HeliosData/data.zip -d data/HeliosData      # Windows PowerShell: Expand-Archive data/HeliosData/data.zip -DestinationPath data/HeliosData
python -m failbudget.clusters --models logistic lgbm cost lgbm_history sequence --report docs/cluster-results.json
python -m failbudget.federated --run A B C
python -m failbudget.federated --report docs/phase3-results.json
python scripts/budget_curves.py
python scripts/readme_tables.py
```

The sequence model takes a few hours on a laptop CPU and phase 3 takes under two. Finished fits are cached in `runs/`. The last script writes every table, the figure and the page in `web/` from the results files.

`python -m failbudget.acme --data data/AcmeTrace/data/job_trace` reproduces the earlier two-cluster benchmark, including its FedAvg baseline ([docs/acme-results.json](docs/acme-results.json)). It also uses job type, so its numbers differ slightly.

## Maintainer and AI assistance

Maintainer: Faozia Fariha

**AI assistance:** the first version was built with OpenAI Codex. The real-data benchmarks, trace audit, federated experiments, literature search and results page were built with Claude (Anthropic).

This project began as TEMPRA, a sequence model that was later dropped.

Code: [MIT](LICENSE). Datasets keep their own terms; cite the NSDI'24 and SC'21 papers when using them.
