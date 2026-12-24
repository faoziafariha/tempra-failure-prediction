# TEMPRA

**Predicting GPU job failures on real production traces, and measuring whether the predictions catch the failures that cost the most.**

## Main finding

On 470,494 real GPU jobs from two LLM-training clusters, a standard failure classifier looks strong but catches almost none of the expensive failures.

If an operator can review the top 10% of jobs in the test period:

| Seren test set (90,118 jobs) | Average precision | Share of failed GPU-hours caught | Share of *all* GPU-hours flagged |
| --- | ---: | ---: | ---: |
| User's recent failure rate | 0.673 | 2% | <1% |
| LightGBM classifier, pooled | 0.731 | 2% | <1% |
| MLP, FedAvg | 0.731 | 1% | <1% |
| LightGBM cost model, pooled | 0.358 | 90% | 88% |
| Largest GPU request first | 0.252 | 70% | 86% |

The costliest 1% of failed jobs hold 90% of failed GPU-hours. Classifiers rank cheap, fast crashes first. The cost model reaches the expensive failures mostly by flagging big jobs, so it is **not** a solution: separating big jobs that fail from big jobs that succeed is the open problem.

"Failed GPU-hours" means GPU time used by jobs that ended in failure. It is an upper bound on waste, because the trace does not say what was checkpointed.

## Federated result

| Average precision | Seren test | Kalos test |
| --- | ---: | ---: |
| MLP, own cluster only | 0.738 | 0.871 |
| MLP, other cluster only | 0.605 | 0.861 |
| MLP, FedAvg | 0.731 | 0.882 |
| MLP, pooled data | 0.738 | 0.886 |

FedAvg is close to pooling without moving job records. It does not clearly beat local training: the day-level 95% intervals overlap (all values in [docs/acme-results.json](docs/acme-results.json)). Means of three seeds. Two clusters are too few for claims about robustness or scale.

## Data

| Trace | Period | Used for | Status |
| --- | --- | --- | --- |
| [AcmeTrace](https://github.com/InternLM/AcmeTrace) (Shanghai AI Lab, NSDI'24, CC BY 4.0) | Mar-Aug 2023 | Submission-time prediction, results above | Done |
| [Alibaba ASI GPU v2026](https://github.com/alibaba/clusterdata/tree/master/cluster-trace-gpu-v2026) (OSDI'26) | Six months, dates withheld | TEMPRA temporal model on hourly GPU/CPU utilisation; clusters as federated clients | Loader tested on fixtures only; **no results yet** |

No trace data is redistributed here. Generated arrays exist only in unit tests, and in the old browser demo under `web/`, which still runs the earlier synthetic model and says so. It should be replaced once a model is trained on the ASI trace.

## Reproduce

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\Activate.ps1
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[dev]"
pytest -q

git clone --depth 1 https://github.com/InternLM/AcmeTrace.git data/AcmeTrace
python -m tempra.acme --data data/AcmeTrace/data/job_trace
```

## Next: the 2026 trace

The pod table is a 352 GB zip. The loader reads only the days you ask for; one day averages about 1.9 GB of download.

```bash
python -m tempra.asi fetch --days 0-0 --output data/asi    # start with one day
python -m tempra.asi audit --input data/asi                # are there enough failures, in how many clusters?
python -m tempra.asi fetch --days 1-6 --output data/asi    # continue only if the audit looks usable
python -m tempra.asi windows --input data/asi --output data/windows.jsonl
python -m tempra.cli train --data data/windows.jsonl --epochs 30 --output runs/asi
```

Run the audit first. The schema has a `Failed` pod state, but how often it appears, and in how many clusters, has not been checked.

## Method

- **Task (Acme):** at submission, predict whether a GPU job ends as FAILED, NODE_FAIL or TIMEOUT. Cancelled and preempted jobs count as not failed.
- **Features:** requested resources, job type, time of day, and the user's history. A past job counts only after it has ended.
- **Split:** 60/20/20 by submission time. Jobs whose outcome was unknown at a split boundary are removed from the earlier part.
- **Federated setup:** equal-weight FedAvg; scaling statistics are combined from per-cluster sums.
- **TEMPRA (ASI):** causal temporal convolutions over utilisation, a GRU over events, and attention pooling.

## Limits

- Kalos has few large failures: 10 jobs hold 98% of its failed GPU-hours in the test period. Its GPU-hour numbers are not reliable.
- User history drives much of the performance, so expect weaker results for new users.
- A FAILED state includes user bugs as well as infrastructure faults.
- No recovery action is executed or evaluated. `policy.py` holds illustrative thresholds only.

## Provenance

The first version was built with OpenAI Codex assistance; the real-data benchmark and trace loader were built with Claude. The portfolio owner should review the code and be able to explain every design choice before presenting it.

Code: [MIT](LICENSE). Datasets keep their own terms; cite the NSDI'24 and OSDI'26 papers when using them.
