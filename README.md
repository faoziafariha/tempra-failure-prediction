# TEMPRA

**Can GPU clusters predict, at submission time, the job failures that cost the most GPU-hours? A benchmark on six real clusters.**

> Status: phase 3 is running. It is **exploratory**: the test sets had already been viewed in phase 2, so its results can suggest conclusions but not confirm them. The plan was committed before any phase 3 run: [docs/phase3-plan.md](docs/phase3-plan.md).

## Main findings so far

1. **How you count changes the answer.** If an operator reviews the top 10% of *jobs*, a failure classifier flags mostly small jobs and misses the expensive failures. If every model may flag the same 25% of *GPU-hours*, that classifier catches clearly more failed GPU-hours than a model trained on cost on Seren, Earth, Saturn and Venus. On Uranus its lead is not clear, and Kalos is too noisy to compare. The price is workload: it flags far more jobs to use up the same budget.
2. **A simple rule is hard to beat on cost.** Ranking jobs by the user's recent failure rate catches about as many failed GPU-hours as LightGBM. LightGBM is better at finding failures in general (average precision), but its lead on costly ones is clear only on Venus.
3. **A model trained on the other five clusters works about as well as one trained on the cluster's own data.** The four Helios clusters share many users, so this is weaker evidence than six independent sites would give.
4. **The TEMPRA sequence model did not earn its place.** LightGBM with a summary of the same job history does about as well.

"Failed GPU-hours" means GPU time used by jobs that ended in failure. It is an upper bound on waste, because the traces do not record checkpoints.

### Share of failed GPU-hours caught when flagging 25% of all GPU-hours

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

### Average precision by training data (LightGBM, mean of three seeds)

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

### Average precision within job-size groups (LightGBM, own data; failure rate in brackets)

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

### TEMPRA minus LightGBM with the same history (average precision, 95% interval)

<!-- tempra -->
| Cluster | Own data | All six | Other five |
| --- | ---: | ---: | ---: |
| Seren | -0.004 (-0.018 to +0.019) | +0.003 (-0.015 to +0.011) | +0.018 (-0.000 to +0.029) |
| Kalos* | -0.009 (-0.061 to +0.003) | -0.008 (-0.014 to -0.002) | -0.016 (-0.027 to -0.011) |
| Earth | +0.000 (-0.012 to +0.003) | -0.001 (-0.013 to -0.000) | -0.001 (-0.018 to -0.000) |
| Saturn | -0.004 (-0.010 to +0.003) | -0.014 (-0.020 to -0.006) | -0.011 (-0.025 to +0.002) |
| Uranus | +0.017 (+0.005 to +0.026) | -0.004 (-0.013 to +0.002) | +0.019 (+0.007 to +0.028) |
| Venus | -0.022 (-0.052 to -0.000) | -0.012 (-0.020 to -0.006) | -0.010 (-0.020 to -0.003) |
<!-- /tempra -->

TEMPRA reads each user's last 20 finished jobs as a sequence. Wins and losses are small and depend on the cluster, so it is dropped from later phases. The code stays so the comparison can be repeated.

### Earth's very high score

<!-- earth -->
LightGBM's ROC-AUC of 0.986 on Earth comes mostly from one burst. One user submitted 73% of the test jobs, and one day holds 62% of the test failures (99% of them from that user). Without that user and that day and the day before, it is 0.832. The user's recent failure rate alone scores 0.981 on the full test set.
<!-- /earth -->

All values, including logistic regression, ROC-AUC and every interval, are in [docs/cluster-results.json](docs/cluster-results.json). `scripts/readme_tables.py` writes these tables from that file.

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

No trace data is redistributed here. Generated arrays appear only in unit tests and in the old browser demo under `web/`, which still runs an earlier synthetic model and says so.

### Data we rejected and why

<!-- rejected -->
**Alibaba ASI GPU trace v2026.** The schema lists `Failed` and `Succeeded` pod states, but we found neither in the hours we read. All 2,259,971 GPU-pod rows of day 0 are `Unknown`. One sampled hour from each of the 185 days (273,421,572 rows) never contains `Failed`, judging by the minimum and maximum state stored in each file; 76 of those days also have `Standby`, which is a capacity status, not an outcome. 78% of day-0 pods disappear with no recorded reason, and guessing that they failed would invent labels.
<!-- /rejected -->

The loader was removed. The audit and check are in [docs/asi-day0-audit.json](docs/asi-day0-audit.json) and [docs/asi-state-check.json](docs/asi-state-check.json); the code that produced them is in commits `834a37d` and `9a85f3b`.

## Method

- **Task:** at submission, predict whether a GPU job ends as FAILED, NODE_FAIL or TIMEOUT. Cancelled jobs count as not failed. RUNNING and SUSPENDED jobs are dropped.
- **Features:** requested GPUs, nodes and CPUs, time of day, and the user's history. Only fields that all six clusters have are used, so job type is left out. A past job counts only after it has ended.
- **Split:** 60/20/20 by submission time within each cluster. Jobs whose outcome was unknown at a boundary are removed from the earlier part.
- **Training data:** the cluster's own jobs, all six pooled, or only the other five.
- **Cost rankings:** failure probability, a model trained on failed GPU-hours, and probability x requested GPUs.
- **Intervals:** three seeds; 95% intervals resample whole days.

## Limits

- The six clusters come from only two organisations.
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
unzip data/HeliosData/data.zip -d data/HeliosData
python -m tempra.clusters --models logistic lgbm cost lgbm_history tempra --report docs/cluster-results.json
python scripts/readme_tables.py
```

The sequence model takes a few hours on a laptop CPU; the rest takes minutes. Finished fits are cached in `runs/clusters`.

`python -m tempra.acme --data data/AcmeTrace/data/job_trace` reproduces the earlier two-cluster benchmark, including its FedAvg baseline ([docs/acme-results.json](docs/acme-results.json)). It also uses job type, so its numbers differ slightly.

## Provenance

The first version was built with OpenAI Codex assistance; the real-data benchmarks and trace audit were built with Claude. The portfolio owner should review the code and be able to explain every design choice before presenting it.

Code: [MIT](LICENSE). Datasets keep their own terms; cite the NSDI'24 and SC'21 papers when using them.
