# Related work

Searched on 24 December 2026: ten web searches on federated, cost-aware and cross-system job failure prediction, plus effort-aware ranking and Byzantine-robust averaging. This is not a systematic review. "We found no paper that..." means only that these searches did not show one.

## Closest papers

| Paper | What it does | What differs here |
| --- | --- | --- |
| [Antici, Borghesi, Kiziltan: Online Job Failure Prediction in an HPC System](https://arxiv.org/abs/2308.15481) (2023) | Predicts failure from submission-time information on one CINECA system. Reports F1, precision and recall per job. | Same prediction moment. We use six GPU clusters, weigh failures by GPU-hours and test on clusters left out of training. |
| [Mallick et al.: Proactive Precision](https://cug.org/proceedings/cug2024_proceedings/includes/files/pap115s2-file1.pdf) (CUG 2024) | Early job failure detection on one 1,027-node HPC system. It cites a 2021 study that evaluated decision trees on logs from two systems; we did not read that study. | Several clusters, a fixed resource budget, transfer between organisations. |
| [Andresen et al.: Predictive Analytics of Compute Cluster Jobs](https://arxiv.org/abs/1806.01116) (2018) | Predicts job outcome from submission attributes on one university cluster. | As above. |
| [Kim et al.: Sibylla](https://www.usenix.org/conference/atc22/presentation/kim-taeyoon) (USENIX ATC 2022) | After a deep-learning job fails, predicts whether a retry will fail again. Measures GPU-hours spent on retries. | We predict before the first run, and use no log text. |
| [Hu et al.: Helios](https://arxiv.org/abs/2109.01313) (SC 2021) | Releases the Helios traces; predicts job information for scheduling and cluster state for energy saving. | We reuse the data for failure prediction. |
| [Zhang et al.: Lumos](https://webpages.charlotte.edu/ddai/data/Lumos_ipdps24.pdf) (IPDPS 2024; abstract and search summary only) | Compares failure patterns across several clusters, including Philly and Helios. | It describes failures; we test whether a model transfers. |
| [Lyu et al.: Model Update Strategies in AIOps](https://arxiv.org/abs/2311.03213) (2023) | Compares ways to update job- and disk-failure models over time on Google, Alibaba and Backblaze data. | We compare training on other clusters, not updating over time. |
| [Jagannathan, Sharma, Taheri: Generic Failure-Prediction Models](https://www.mdpi.com/2079-9292/14/17/3386) (Electronics 2025; partly read) | Trains node-failure models on one Grid5000 cluster and applies them to other sites. | Closest cross-site test we found, but for nodes, not jobs, and without a resource budget. |

## Where the main ideas already exist

- **Ranking under a fixed effort budget is not new.** Effort-aware defect prediction asks how many defects are found when only 20% of the changed lines may be inspected, and simple rules are known to be strong baselines there: [Huang, Xia, Lo](https://doi.org/10.1007/s10664-018-9661-2) (Empirical Software Engineering 2018). Our 25% GPU-hour budget is the same idea applied to GPU jobs.
- **Standard metrics misleading for HPC failure prediction is not new.** [Boixaderas et al.](https://upcommons.upc.edu/server/api/core/bitstreams/d7237bbb-f093-4e78-b03c-4e6fe03bc42b/content) argue that precision, recall and F1 are not enough for memory-error prediction, and count node-hours saved instead.
- **Federated failure prediction exists for equipment and disks.** [Pruckovskaja et al.](https://arxiv.org/abs/2304.11101) (2023) compare FedAvg, FedProx and others on maintenance data, including Backblaze disks.
- **Robust averaging is known to cost accuracy when clients differ**, even without an attack: [an experimental study](https://arxiv.org/abs/2302.07173) and [Karimireddy, He, Jaggi](https://arxiv.org/abs/2006.09365) (search summaries only).

## What we can and cannot claim

- We found no paper that trains a **federated model for GPU job failure** across real clusters, or that compares **job-count and GPU-hour review budgets** for it. That is a gap in these searches, not proof of novelty.
- FedAvg, FedProx, median, trimmed mean, Krum, label flipping and scaled updates are all existing methods. Nothing here is a new algorithm.
- The contribution is a measurement study on public data.
